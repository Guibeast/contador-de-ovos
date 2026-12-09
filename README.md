# Contador de ovos

Visão computacional que conta ovos numa esteira de granja de postura industrial, a
partir do vídeo de uma câmera fixa. Detector YOLO11n treinado com 3.262 ovos rotulados,
contagem por fluxo com linha de travessia e um app local (o Estúdio) para rotular,
treinar, calibrar, avaliar e contar ao vivo.

*English summary: computer-vision egg counter for an industrial layer-farm conveyor.
YOLO11n trained on 3,262 labeled eggs; median signed error of −0.48% against manual
counts across 8 training runs, versus −2.6% for a classical watershed baseline. Built
with a local studio app for labeling, training, calibration and live counting.*

## Resultado

Medido contra contagem manual (8 quadros, 731 ovos contados à mão) no trecho denso da
esteira, onde os ovos ficam encostados uns nos outros:

| Método | Erro assinado | Como foi medido |
| --- | --- | --- |
| Baseline clássica (Otsu + watershed) | −2,6% | `avaliar.py` |
| Detector YOLO11n | **−0,48%** | mediana de 8 treinos com sementes diferentes, todos dentro do alvo de ±1% |
| Detector, total do fluxo | +0,7% | `avaliar.medir_fluxo()` |

Dois cuidados com esses números:

- A própria contagem manual tem ±0,55% de divergência entre duas pessoas. O erro do
  detector já está na mesma ordem da régua que o mede.
- Validado em uma esteira, com vídeo gravado. Ainda não rodou instalado na granja.

## O que aprendi no caminho

- **Medir antes de escolher modelo.** A esteira anda ~10 cm/s e o ovo leva ~4 s para
  cruzar o quadro: 5 fps bastam e o rastreamento não é o problema. O problema é ovo
  encostado em ovo, que a baseline conta como um só.
- **Um treino só mente.** Treinar o mesmo lote três vezes deu de −0,68% a +1,09%. O
  número declarado passou a ser a mediana de vários treinos, nunca o melhor.
- **Limiar de confiança no centro do platô, não na borda.** Isso derrubou a variação
  entre treinos de 1,77 para 0,82 ponto percentual.
- **Mais dado não ajudava.** Quadruplicar os quadros rotulados (8 para 32) mexeu menos
  no erro do que trocar a semente do treino.

## Arquivos

| Arquivo | O que faz |
| --- | --- |
| `contador.py` | Contagem por fluxo: detecção, linha de travessia, overlay |
| `estudio.py` | App local (http://localhost:8531): rotular, treinar, calibrar, avaliar, contar ao vivo |
| `treino.py` | Escolha de quadros, divisão treino/validação e treino do detector |
| `avaliar.py` | Erro do contador contra a contagem manual |
| `rotular.py` | Contagem manual de referência e rótulos de treino |
| `experimento_sementes.py` | Treina N vezes com sementes diferentes e mede a dispersão |
| `painel.py` | Gera um painel HTML com vídeo, métricas e gráficos |
| `extrair_frames.py` | Extrai quadros e folha de contato de um vídeo |

## Rodar

```bash
pip install -r requirements.txt
python estudio.py            # abre o Estúdio no navegador
python contador.py video.mp4 --overlay saida.mp4
```

Os vídeos, as imagens e os rótulos não estão no repositório: são da granja.

Projeto feito com um sócio que trabalha na granja, como tentativa de startup.

Autor: [Guilherme Gontijo](https://github.com/Guibeast)

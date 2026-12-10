# Egg Counter

Computer vision that counts eggs on the conveyor belt of an industrial layer farm, from
a fixed camera's video. A YOLO11n detector trained on 3,262 labeled eggs, flow counting
with a crossing line, and a local app (the Studio) to label, train, calibrate, evaluate
and count live.

The code and its comments are in Portuguese.

## Results

Measured against manual counts (8 frames, 731 eggs counted by hand) on the dense stretch
of the belt, where eggs touch each other:

| Method | Signed error | How it was measured |
| --- | --- | --- |
| Classical baseline (Otsu + watershed) | −2.6% | `avaliar.py` |
| YOLO11n detector | **−0.48%** | median of 8 training runs with different seeds, all within the ±1% target |
| Detector, full flow total | +0.7% | `avaliar.medir_fluxo()` |

Two caveats about these numbers:

- The manual count itself has ±0.55% disagreement between two people. The detector's
  error is already on the same order as the ruler that measures it.
- Validated on one conveyor, on recorded video. It has not yet run installed at the farm.

## What I learned along the way

- **Measure before choosing a model.** The belt moves ~10 cm/s and an egg takes ~4 s to
  cross the frame: 5 fps is enough and tracking is not the problem. The problem is eggs
  touching each other, which the baseline counts as one.
- **A single training run lies.** Training the same batch three times gave anywhere
  from −0.68% to +1.09%. The reported number became the median of several runs, never
  the best one.
- **Put the confidence threshold in the middle of the plateau, not at its edge.** That
  cut the run-to-run spread from 1.77 to 0.82 percentage points.
- **More data did not help.** Quadrupling the labeled frames (8 to 32) moved the error
  less than changing the training seed.

## Files

| File | What it does |
| --- | --- |
| `contador.py` | Flow counting: detection, crossing line, overlay |
| `estudio.py` | Local app (http://localhost:8531): label, train, calibrate, evaluate, count live |
| `treino.py` | Frame selection, train/validation split and detector training |
| `avaliar.py` | Counter error against the manual count |
| `rotular.py` | Reference manual count and training labels |
| `experimento_sementes.py` | Trains N times with different seeds and measures the spread |
| `painel.py` | Builds an HTML dashboard with video, metrics and charts |
| `extrair_frames.py` | Extracts frames and a contact sheet from a video |

## Run

```bash
pip install -r requirements.txt
python estudio.py            # opens the Studio in the browser
python contador.py video.mp4 --overlay saida.mp4
```

The videos, images and labels are not in the repository: they belong to the farm.

Built with a partner who works at the farm, as a startup attempt.

Author: [Guilherme Gontijo](https://github.com/Guibeast)

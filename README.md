# Pingo (`conta-breja`)

Contagem de estoque de geladeira de bar por visão computacional — **rodando local em ~1.3s/foto** (Apple Silicon MPS).

Do primeiro script (`v1`, `yolo11m` só contando `bottle`) até uma app mobile completa com modelo próprio (`v3`, **YOLO26s + SigLino/DINOv3 + Sub-Center ArcFace** sobre dataset sintético de 1.200+ imagens + labels reais) em **48 horas**.

- **Model weights (Hugging Face):** https://huggingface.co/psukhopompos/pingo-v3 *(também em [GitHub Release v3.0.0](https://github.com/psukhopompos/pingo/releases/tag/v3.0.0))*
- **Comunidade / Builders (Discord):** https://discord.gg/47StyB2WFs

---

## O que tem aqui

| Camada | Stack | Detalhe |
|---|---|---|
| **Stage 1 (Detector)** | Fine-tuned **YOLO26s** (`breja_yolo26_v3.pt`) | NMS-free + STAL, 4 classes: `bottle`, `can`, `pack_6x`, `fardo_12x` |
| **Stage 2 (SKU ID)** | **SigLino + Sub-Center ArcFace** (`sku_arcface_v3.pt`) | DINOv3 (`384d`) + SigLIP2 (`768d`) + histograma de cor (`64d`) → embedding `256d`, 28 classes |
| **Deep Scan (opcional)** | Local `facebook/sam3.1` (`🔍 Lupa`) | Segmentação semântica sob demanda |
| **Loop de aprendizado** | Protótipos por bar em SQLite | Tocar numa caixa pra corrigir SKU/custo/fardo (`x1/x6/x12/x24`) atualiza o banco local |
| **UI Mobile / PWA** | FastAPI + HTML/SVG + mascote Pingo | Dark mode OLED de boteco (`DESIGN_SYSTEM.md`), `/traces` visuais |

---

## Métricas (v3)

- **Latência Stage 1+2:** caiu de `~12s` → **`~1.3s / foto`** (Apple M2 MPS, quente)
- **Dataset de treino (`splits_summary.json`):** `1.278` imagens (`1.200` sintéticas + `26` reais teacher-labeled upsampled 3×), **44.084 instâncias** (`bottle`: 21.655, `can`: 20.528, `pack_6x`: 1.158, `fardo_12x`: 743)
- **ArcFace Val (`sku_arcface_v3_metrics.json`):** `top1 = 1.0`, `macro_f1 = 1.0` em `253` crops de validação (`28` SKUs) — *nota honesta: esse score vem do split interno do próprio dataset sintético/real do projeto; em geladeiras novas/ângulos inéditos, use o loop de correção pra calibrar.*

---

## Como rodar local

```bash
git clone https://github.com/psukhopompos/pingo.git
cd pingo
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Opcional: defina seu próprio PIN (padrão: 1234)
export PINGO_PIN=1234

# Na primeira subida, os pesos são baixados automaticamente de
# https://huggingface.co/psukhopompos/pingo-v3
# (ou baixe manualmente da Release v3.0.0 para models/)
uvicorn app:app --host 0.0.0.0 --port 8787
```

Acesse:
- App mobile: `http://localhost:8787`
- Traces visuais: `http://localhost:8787/traces`

*(Para usar o `🔍 Lupa` opcional com SAM 3.1 ou o classificador VLM local via MLX Gemma 4, baixe os modelos separadamente — o pipeline principal roda só com os pesos de `psukhopompos/pingo-v3` + backbones do Hugging Face.)*

---

## Estrutura

```
app.py                   # API FastAPI + /traces
detector.py              # Stage 1: YOLO26s (+ auto-download HF)
sku_engine.py            # Stage 2: DINOv3 + SigLIP2 + Sub-Center ArcFace (+ auto-download HF)
train_sku_frontier.py    # Treino do ArcFace 256d
stitcher.py              # Costura multi-foto
catalog.py               # Catálogo padrão de SKUs (garrafa, lata, pack x6, fardo x12)
db.py                    # SQLite (WAL) + protótipos + traces
hes.py                   # Métrica HES de avaliação
local_vlm.py             # Fallback VLM local opcional (MLX)
static/                  # PWA + 4 estados SVG do mascote Pingo
training_scripts/        # synth_frontier.py, build_splits.py, train_yolo26.py
models/                  # sku_arcface_v3_metrics.json (pesos vivem no Hugging Face)
DESIGN_SYSTEM.md         # Paleta, tipografia e direção do mascote Pingo
```

---

## Licença

MIT — use, modifique, evolua e construa em cima.

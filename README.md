# Pingo (`conta-breja`)

> **Status: prova de conceito pra piloto quente** (não é produto final validado em escala).
> Construído em 48 horas pra provar viabilidade ponta-a-ponta numa geladeira real de bar — e **agora aberto pra comunidade construir o benchmark real e a V4.**

- **Pesos (Hugging Face):** https://huggingface.co/psukhopompos/pingo-v3 *(também em [GitHub Release v3.0.0](https://github.com/psukhopompos/pingo/releases/tag/v3.0.0))*
- **Builders / Piloto (Discord):** https://discord.gg/47StyB2WFs
- **Licença:** **AGPL-3.0** *(alinhada com Ultralytics YOLO)*

---

## Próximo passo (o que precisa acontecer pra virar produção)

Honestamente, **ainda não sabemos o quão bom o Pingo é em geladeiras inéditas.** O que destrava o próximo salto:

1. **Eval cego de verdade:** `100+` fotos reais de bares diferentes (ângulos, luz ruim, vidro embaçado), contadas por humanos — zero vazamento do treino.
2. **Teste de rejeição (`out-of-catalog`):** ligar `include_reject: true` e medir falsos positivos em marcas/embalagens que não estão no catálogo.
3. **Benchmark de latência frio vs. quente:** separar cold-start/warmup, upload da foto no celular, rede e compute MPS.
4. **Pilotos reais (V4):** rodar o loop de correção dentro de bares reais e transformar cada erro em dado de calibração.

Se você quer ajudar a montar esse benchmark ou testar no seu bar, entra no [Discord](https://discord.gg/47StyB2WFs).

---

## Evals reais (v3) — sem maquiar

### Stage 1 — Detector (`YOLO26s`, `yolo26s_v3/results.csv`)
Treino balanceado com `1.278` imagens (`1.200` sintéticas + `26` reais teacher-labeled upsampled 3×), **`44.084` instâncias** (`bottle`: 21.655, `can`: 20.528, `pack_6x`: 1.158, `fardo_12x`: 743).

| Métrica | Ep 14 (pico mAP) | Ep 18 (final) |
|---|---:|---:|
| **Precision** | `0.613` | **`0.694`** |
| **Recall** | `0.614` | **`0.560`** |
| **mAP@50** | **`0.657`** | `0.635` |
| **mAP@50-95** | **`0.412`** | `0.395` |

> **Limitação crítica:** a validação do Stage 1 tem apenas **`11` imagens reais** (e somente **`3` instâncias de `fardo_12x`**). Variância altíssima — esses números **não** garantem generalização pra outros bares.

### Stage 2 — SKU ID (`Sub-Center ArcFace`, `sku_arcface_v3_metrics.json`)
- `top1 = 1.0`, `macro_f1 = 1.0` em `253` crops de validação (`28` SKUs; `1.100` crops de treino).
- **Limitação crítica:** split interno **in-distribution** (mesmas marcas, iluminação e origem dos dados de treino) e **`include_reject: false`** — ou seja, **ainda não mede rejeição de itens fora do catálogo.**

### Latência observada
- **Compute local quente (Apple M2 MPS):** **`~1.3s / foto`** (Stage 1 + Stage 2).
- **Teste real no celular (ponta-a-ponta com upload/rede):** registramos **`5.1s`** (e **`9.0s`** em um scan anterior, possivelmente sem warmup completo no MPS + overhead de envio/rede). Ainda falta um benchmark controlado frio vs. quente.

---

## Arquitetura

| Camada | Stack | Detalhe |
|---|---|---|
| **Stage 1 (Detector)** | Fine-tuned **YOLO26s** (`breja_yolo26_v3.pt`) | NMS-free + STAL, 4 classes: `bottle`, `can`, `pack_6x`, `fardo_12x` |
| **Stage 2 (SKU ID)** | **SigLino + Sub-Center ArcFace** (`sku_arcface_v3.pt`) | DINOv3 (`384d`) + SigLIP2 (`768d`) + histograma de cor (`64d`) → `256d`, 28 SKUs |
| **Deep Scan (opcional)** | Local `facebook/sam3.1` (`🔍 Lupa`) | Segmentação semântica sob demanda |
| **Loop de aprendizado** | Protótipos por bar em SQLite | Tocar numa caixa pra corrigir SKU/custo/fardo (`x1/x6/x12/x24`) atualiza o banco local |
| **UI Mobile / PWA** | FastAPI + HTML/SVG + mascote Pingo | Dark mode OLED de boteco (`DESIGN_SYSTEM.md`), `/traces` visuais |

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

*(Para usar o `🔍 Lupa` opcional com SAM 3.1 ou o fallback VLM local via MLX Gemma 4, baixe os modelos separadamente.)*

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

**GNU AGPL-3.0** — veja [LICENSE](LICENSE).

Qualquer builder ou bar pode usar, estudar, rodar local e modificar livremente. Se você rodar uma versão modificada como serviço em rede/SaaS, precisa disponibilizar o código-fonte das suas alterações sob a mesma licença. Alinhado também com a licença `AGPL-3.0` do **Ultralytics YOLO**. *(Para uso comercial fechado sem obrigação de abertura, entre em contato pelo Discord.)*

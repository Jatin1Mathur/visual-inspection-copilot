# Visual Inspection Copilot

![ci](https://github.com/Jatin1Mathur/visual-inspection-copilot/actions/workflows/ci.yml/badge.svg)

AI visual quality inspection for hot-rolled steel strip: **PyTorch** image classification,
**YOLOv8** object detection exported to **ONNX**, and a **RAG** assistant that writes a graded,
source-cited inspection report from a defect catalogue, served through **FastAPI**.

```
image ──► ResNet-18 (PyTorch) ──► defect type + confidence ──┐
     └──► YOLOv8n (ONNX Runtime) ──► boxes ──► affected area ─┤
                                                              ▼
              severity rules (fixed, from the work instruction) ──► none / minor / major / needs review
                                                              ▼
 knowledge base ──► chunks ──► embeddings ──► Chroma ──► retrieve causes + actions + rules
                                                              ▼
                         writer (template, or local LLM via Ollama + LangChain)
                                                              ▼
              report  ──► citation check: every cited source must be a retrieved chunk
```

## Results

All numbers are on the **held-out test split** (270 images, 45 per class), which was used only
once, after model selection on the validation split. Trained on a 2-core CPU, no GPU.

| Component | Metric | Result |
|---|---|---|
| ResNet-18 classifier, trained from scratch, 20 epochs | accuracy / macro F1 | **97.8 % / 0.978** (264 / 270) |
| YOLOv8n detector, COCO-pretrained, fine-tuned 40 epochs at 224 px | mAP@0.5 / mAP@0.5:0.95 | **0.732 / 0.414** |
| Detector exported to ONNX | mAP@0.5 after export | 0.729 |
| ONNX Runtime, CPU, single image | median / p95 latency | **11.6 ms / 14.8 ms** |
| RAG retrieval, TF-IDF baseline, 32 labelled questions | hit rate @3 / MRR | **90.6 % / 0.891** |
| ... of which 8 hard paraphrases | hit rate @3 | 62.5 % (5 / 8) |

Per-class detection AP@0.5: scratches 0.95, patches 0.91, pitted surface 0.83, inclusion 0.81,
rolled-in scale 0.49, crazing 0.41. Crazing covers the whole surface with no clear edges, so its
boxes are ambiguous; this is a known weakness of NEU-DET labels, not only of the model.

Classifier errors: 4 inclusions predicted as pitted surface, 2 pitted surfaces predicted as
crazing (`reports/figures/confusion_matrix.png`).

![Grad-CAM](reports/figures/gradcam.png)
![Detections](reports/figures/detections.png)

## Dataset

NEU surface defect database, detection version (NEU-DET; Song and Yan, Northeastern University):
1,800 grayscale 200 x 200 images of hot-rolled steel strip, 6 classes x 300, with 4,186 Pascal VOC
boxes. Split 70 / 15 / 15 per class with a fixed seed (`data/split_manifest.csv`). The dataset is
not redistributed here: download it and place it in `data/raw/IMAGES` and `data/raw/ANNOTATIONS`.

## Quick start

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"

python -m vic.data                              # parse VOC, stratified split, YOLO export
python -m vic.classify all --epochs 20          # add --pretrained for ImageNet weights
python -m vic.gradcam
python -m vic.detect all --epochs 40            # train, test mAP, ONNX export, latency
python -m vic.rag.evaluate --embedder tfidf

pytest -q                                       # 24 tests
python scripts/check_metrics.py                 # quality gate
uvicorn vic.api:app --port 8000                 # then open http://localhost:8000/docs
```

With a local LLM (needs [Ollama](https://ollama.com)):

```bash
ollama pull llama3.2 && ollama pull nomic-embed-text
python -m vic.rag.evaluate --embedder ollama:nomic-embed-text
VIC_WRITER=ollama:llama3.2 VIC_EMBEDDER=ollama:nomic-embed-text uvicorn vic.api:app
```

Docker (after training): `docker build -t vic . && docker run -p 8000:8000 vic`

## API

| Endpoint | Purpose |
|---|---|
| `POST /inspect` | image upload, returns class probabilities, boxes and the report; 413 if > 5 MB, 422 if not an image |
| `POST /ask` | search the knowledge base, returns chunks with scores and sources |
| `GET /health` | model and configuration status |

Example output: `reports/example_inspection.json`.

## Design decisions

- **Severity is rule-based, not LLM-based.** A release decision must be reproducible and
  auditable, so the thresholds live in code and in the work instruction. The LLM only explains.
- **Grounding is checked, not assumed.** The writer must list the chunk ids it used; any id that
  was not retrieved is dropped and the report is marked `grounded: false` (tested with a writer
  that invents a source).
- **Exact search on a small knowledge base.** Vectors and metadata live in Chroma; below 5,000
  chunks the search is exact cosine similarity, because approximate HNSW search gave slightly
  different rankings between runs. Above that, Chroma's HNSW index is used.
- **Offline fallbacks.** TF-IDF embeddings and a template writer let the tests and CI run without
  a model server, the same pattern as a mock in unit tests.
- **Honest evaluation.** One fixed test split, model selection on validation only, a hard
  paraphrase subset for retrieval, and a CI gate on committed metrics (`data/thresholds.json`).

## Limitations and next steps

- Crazing and rolled-in scale detection are weak (AP@0.5 0.41 and 0.49). Next: larger input size,
  longer GPU training, and merging overlapping crazing boxes.
- TF-IDF misses paraphrases (5 of 8 on the hard subset); neural embeddings via Ollama should help.
  The Ollama writer and embedder are implemented but were not benchmarked in this run.
- The knowledge base is an illustrative example, not a real plant standard.
- Next: a vision-language model (e.g. Qwen2-VL via Ollama) to describe each defect in words.

## Project layout

```
src/vic/
  data.py        VOC parsing, stratified split, YOLO export
  classify.py    ResNet-18 training loop, evaluation, confusion matrix
  gradcam.py     Grad-CAM with forward / backward hooks
  detect.py      YOLOv8 fine-tuning, test mAP, ONNX export, CPU latency
  pipeline.py    image -> class -> boxes -> report
  api.py         FastAPI service
  rag/           chunking, embeddings + Chroma, severity rules + report writers, evaluation
knowledge/       defect catalogue and inspection work instruction (markdown)
data/            split manifest, RAG golden questions, metric thresholds
reports/         metrics JSON and figures from the run above
tests/           24 pytest tests
```

See `LEARNING.md` for a day-by-day walkthrough of every component.

## License

MIT for the code. NEU-DET belongs to its authors; cite Song and Yan (2013) when you use it.

# Learning guide

Work through the project in this order. For each step: read the file, run the command, then
answer the questions without looking. If you can explain every answer out loud, you can defend
this project in a technical interview.

## Day 1: data (`src/vic/data.py`)

Run `python -m vic.data`.

- NEU-DET has 1,800 grayscale 200 x 200 images, 300 per class, 6 classes. Each image has one
  defect type but can have several boxes (4,186 boxes in total).
- Annotations are Pascal VOC XML (`xmin, ymin, xmax, ymax` in pixels). YOLO needs
  `class cx cy w h`, all divided by the image size. `to_yolo_lines` does this conversion.
- The split is **stratified**: every class is split 70 / 15 / 15 separately, so each split has
  the same class balance. The seed makes it reproducible; `data/split_manifest.csv` records it.

Questions
1. Why do we clip boxes and drop zero-width boxes?
2. Why is the test split never used to pick the best epoch?
3. What would go wrong if you split by random image without stratifying, on a small dataset?

## Day 2: classification in PyTorch (`src/vic/classify.py`)

Run `python -m vic.classify train --epochs 20` then `python -m vic.classify evaluate`.

- `build_model` takes torchvision's ResNet-18 and replaces the final layer (`fc`) with a
  6-output layer. With `--pretrained` it starts from ImageNet weights (transfer learning).
- The training loop is the standard PyTorch pattern: `zero_grad -> forward -> loss -> backward
  -> optimizer.step -> scheduler.step`.
- `CrossEntropyLoss(label_smoothing=0.1)` stops the model from becoming over-confident.
- `OneCycleLR` raises then lowers the learning rate in one cycle; it trains fast and stably.
- Augmentation: flips and 90-degree rotations are valid because a scratch is still a scratch
  when the image is turned. We do **not** use colour changes beyond small brightness/contrast
  changes, because the images are grayscale.
- The best epoch is chosen on the **validation** split; the test split is used once at the end.

Questions
1. What does `model.eval()` change, and why must you call it before validation?
2. Why `torch.no_grad()` during evaluation?
3. What is the difference between accuracy and macro F1, and when do they differ?
4. Read the confusion matrix: which two classes are confused most, and why might that be?

## Day 3: Grad-CAM (`src/vic/gradcam.py`)

Run `python -m vic.gradcam`.

- A forward hook saves the activations of `layer4` (the last conv block). A backward hook saves
  the gradient of the predicted class score with respect to those activations.
- Each feature map is weighted by its mean gradient, the weighted maps are summed, negative
  values are removed with ReLU, and the result is upscaled to image size.
- Use it to check that the model looks at the defect, not at the background or image borders.

Questions
1. Why do we take the ReLU?
2. Why use the last conv block, not the first?

## Day 4: detection with YOLOv8 (`src/vic/detect.py`)

Run `python -m vic.detect all --epochs 40`.

- We start from `yolov8n.pt` (trained on COCO) and fine-tune on NEU-DET.
- **mAP@0.5**: for each class, sort predictions by confidence, count a prediction as correct if
  its box overlaps a true box with IoU >= 0.5, compute average precision (area under the
  precision-recall curve), then average over classes. **mAP@0.5:0.95** averages over IoU
  thresholds from 0.5 to 0.95, so it also rewards tight boxes.
- **ONNX** is a framework-independent model format; ONNX Runtime runs it fast on CPU without
  PyTorch, which is how models are often deployed on shop-floor PCs.

Questions
1. What is IoU? Compute it for two boxes by hand.
2. Why is crazing usually the hardest class to detect? (Look at its boxes.)
3. What does non-maximum suppression do?

## Day 5: RAG (`src/vic/rag/`)

Run `python -m vic.rag.evaluate --embedder tfidf`.

- **Chunking** (`knowledge.py`): each markdown section becomes one chunk, with title and
  section in the text so retrieval can match them.
- **Embedding + vector store** (`retriever.py`): chunks are turned into vectors and stored in
  Chroma with cosine distance. The query is embedded the same way and the closest chunks are
  returned. A metadata filter (`defect=...`) limits search to one defect's entry.
- **Generation** (`report.py`): the LLM gets only the retrieved chunks and must list the ids it
  used. We check every cited id was really retrieved (`grounded`). Severity is computed by fixed
  rules, never by the LLM, because a safety-relevant decision must be reproducible.
- **Evaluation** (`evaluate.py`): 32 labelled questions, including 8 hard paraphrases that share
  few words with the documents. TF-IDF matches words, so it misses paraphrases; neural
  embeddings (`--embedder ollama:nomic-embed-text`) match meaning. Compare both.

Questions
1. What is the difference between RAG and fine-tuning an LLM? When would you pick each?
2. Why chunk by section instead of fixed 500-character pieces here?
3. How do you know a RAG answer is not hallucinated? (Name two checks in this code.)
4. What do hit rate @3 and MRR measure?

## Day 6: service and quality (`src/vic/api.py`, `tests/`, `.github/workflows/ci.yml`)

Run `pytest -q` and `uvicorn vic.api:app --port 8000`, then open `http://localhost:8000/docs`.

- `/inspect` takes an image and returns class probabilities, boxes and the report.
- Bad uploads return 422, not a server error.
- CI runs lint, tests and `scripts/check_metrics.py`, which fails the build if a committed
  test metric drops below `data/thresholds.json`.

## Running it yourself on a GPU (recommended)

On Google Colab (free GPU) the full training takes a few minutes:

```bash
pip install -e ".[dev]"
python -m vic.data
python -m vic.classify all --epochs 30 --pretrained   # ImageNet start, usually higher accuracy
python -m vic.detect all --epochs 100 --device 0
```

Then update the numbers in the README and your CV with **your** results.

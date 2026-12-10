# big-asimov

Code for my MSc thesis at Politecnico di Milano (2024): **Towards a Unified Evaluation System for Personalized Generative Models**.

Image generators that make pictures of a specific person have no shared way to be judged, so teams pick models by eye. The thesis, written with the AI research team at KRNL, reviews the metrics in use, selects a set that holds up in production, and designs a modular evaluation system. This repo is its prototype.

The prototype runs every model on the same faces and scores how much of each identity survives, so models are compared on the same data and metrics.

- **Models** (`big_asimov/models/`): stand-ins that degrade the image by a known amount (Gaussian noise, pixelation, and harder variants of both), so you can watch the metrics respond. A real generator plugs in by subclassing `BaseModel`.
- **Metrics** (`big_asimov/evaluation_module/metrics/`): DINO (ViT-B/16) and CLIP-I cosine similarity between the original and processed image.
- **Data**: a sample of synthetic faces from SFHQ in `big_asimov/data/`.

## Results

![Evaluation results](big_asimov/evaluation_results_table.png)

## Run

```bash
poetry install
cd big_asimov && poetry run python main.py
```

Processed images land in `big_asimov/processed_images/`; scores are printed and plotted.

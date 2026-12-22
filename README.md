# movie recommender from scratch!

reproducing two classic collaborative filtering papers from scratch in pure numpy and pandas on movielens-100k, plus a small web app to actually play with it.

- herlocker et al. (sigir 1999) — user-based knn
- sarwar et al. (www 2001) — item-based knn

## how to run

```bash
pip install -r requirements.txt
```

start the web app:

```bash
python web.py
```

or run the full experiment pipeline (benchmarks, figures, latex pdfs, notebook):

```bash
python main.py
```

## what's inside

- `src/` — data pipeline, baselines, user-knn, item-knn, evaluation, figure & notebook builders
- `ui/` — frontend for the web app
- `docs/` — latex report, slides, study notes, and screenshots

## screenshots

![](docs/screenshots/screenshot1.png)
![](docs/screenshots/screenshot5.png)
![](docs/screenshots/screenshot3.png)
![](docs/screenshots/screenshot4.png)
![](docs/screenshots/screenshot2.png)

## report

![](docs/screenshots/report_preview.png)

## presentation

![](docs/screenshots/presentation_preview.png)

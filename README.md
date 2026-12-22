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

run the unit tests:

```bash
pytest -v
```

## what's inside

- `src/` — data pipeline, baselines, user-knn, item-knn, evaluation, figure & notebook builders
- `tests/` — pytest unit tests for pipeline, baselines, kNN engines, evaluation, and web API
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

## what we found

- `n/50` significance weighting helps user-knn way more than switching similarity metrics
- mean-centering is essential — raw unnormalized averages are over 0.30 mae worse
- item-knn does not beat tuned user-knn on sparse splits (`x <= 0.5`) when user-knn uses `n/50`
- shrinking item models too much drops coverage heavily
- small setup choices can flip a paper's main claim
- we should always check coverage along with error
- **being honest about limitations and edge cases teaches way more than chasing prettier numbers**

# Week 6: Application Deployment

## Application

The Scientific Limitation Auditor is a local Flask application that classifies a scientific passage into one of the four Week 5 categories. It loads the existing `dataset/models/final_pipeline.joblib` model bundle and runs the same inference preprocessing used during corpus preparation: Unicode and whitespace normalization, citation artifact removal, and lowercase spaCy lemmatization with punctuation and whitespace tokens omitted.

The interface is served at `/`. Users can paste a passage or upload a selectable-text PDF. The PDF route extracts text blocks, splits them into passages, predicts a class for each, and displays passages predicted as a limitation class with their page number and model score. Passages predicted as `no_limitation` are omitted. Displayed passages are candidates for review, not confirmed limitations. Scanned/image-only PDFs are unsupported because the application does not use OCR.

The JSON API is `POST /api/predict` with `{"text": "..."}`. Its response contains the predicted category, the model probability for that prediction, probabilities for all classes, and the number of processed words. PDF analysis is available at `POST /api/analyze-pdf` using multipart form data with a `file` field. `GET /health` reports service status and the available classes. Invalid, empty, overlong, and malformed requests receive an explanatory JSON error.

## Run locally

From the repository root, install the Week 6 dependencies in the project environment:

```powershell
.\env\Scripts\python.exe -m pip install -r requirements-week6.txt
```

The spaCy model `en_core_web_sm` must also be installed. If it is missing:

```powershell
.\env\Scripts\python.exe -m spacy download en_core_web_sm
```

PDF extraction uses PyMuPDF and reads embedded/selectable PDF text without OCR. Uploads are limited to 20 MB and 100 pages.

Start the service:

```powershell
& .\env\Scripts\python.exe src\app.py
```

Open `http://127.0.0.1:5000`. To call the API from PowerShell:

```powershell
Invoke-RestMethod -Uri http://127.0.0.1:5000/api/predict -Method Post `
  -ContentType 'application/json' -Body '{"text":"Our evaluation is limited by the small number of domains."}'
```

Set `SRA_MODEL_PATH` to use a different compatible model bundle. Set `PORT` to change the local port. The server binds to loopback by default.

## Deploy on Render

`render.yaml` configures a free Python web service, installs the app and spaCy model, starts Gunicorn, and checks `/health`. The deploy needs the source code and `dataset/models/final_pipeline.joblib` in a Git repository connected to Render. The included `.gitignore` excludes the local virtual environment and generated/raw dataset folders. You can keep the source repository private and connect it to Render through your Git provider.

In Render, create a new Blueprint from the connected Git repository and apply `render.yaml`. Render will provide the public `onrender.com` address when the first deployment succeeds. Free instances can sleep when idle, so the first request after inactivity can take about a minute. Free services have monthly usage limits and are intended for demos.

## Model and evaluation

The application uses the selected Week 5 pipeline: lemmatized Bag of Words, chi-square feature selection, and balanced logistic regression. The saved Week 5 test summary reports accuracy **0.8982**, macro-F1 **0.6745**, and weighted-F1 **0.8959** on 1,640 test passages. These are the model's recorded offline test results, not a new evaluation on user-entered text.

## Testing and limitations

The service can be checked at `/health`, and `/api/predict` can be exercised with valid text as well as empty or malformed requests. The first request may take longer while spaCy and the model initialize at startup. The model predicts from the four trained classes and is a research aid; it does not verify whether a passage is truly a limitation. Probability values are classifier scores and should not be interpreted as calibrated certainty. This setup is suitable for local demonstration; external hosting would need production server and operational configuration.

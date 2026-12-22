"""Local web application for the Scientific Limitation Auditor."""
from __future__ import annotations

import os
import re
import io
from pathlib import Path

import joblib
import pymupdf
import spacy
from flask import Flask, jsonify, render_template_string, request

try:
    from .prepare_data import normalize_text, remove_citation_artifacts
except ImportError:  # direct launch: python src/app.py
    from prepare_data import normalize_text, remove_citation_artifacts

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = Path(os.environ.get("SRA_MODEL_PATH", ROOT / "dataset/models/final_pipeline.joblib"))
MAX_TEXT_CHARS = 20_000
MAX_PDF_BYTES = 20 * 1024 * 1024
MAX_PDF_PAGES = 100
NO_LIMITATION = "no_limitation"

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_PDF_BYTES + 1_000_000  # allow a PDF plus multipart form overhead
model_bundle = joblib.load(MODEL_PATH)
pipeline = model_bundle["pipeline"]
classes = list(model_bundle["classes"])
nlp = spacy.load("en_core_web_sm", disable=["ner"])

PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Scientific Limitation Auditor</title><style>
*{box-sizing:border-box}body{margin:0;background:#f3f5f8;color:#17233b;font:16px system-ui,sans-serif}
main{max-width:850px;margin:7vh auto;padding:36px;background:white;border:1px solid #e1e6ee;border-radius:18px;box-shadow:0 14px 40px #14223a12}
h1{margin:0 0 8px;font-size:2rem}p{line-height:1.55;color:#56647a}.eyebrow{color:#3159a5;font-size:.78rem;font-weight:700;letter-spacing:.12em;text-transform:uppercase}
textarea{width:100%;min-height:230px;padding:16px;border:1px solid #cbd4e1;border-radius:10px;font:inherit;resize:vertical}textarea:focus{outline:3px solid #dce7ff;border-color:#5275c7}
button{margin-top:14px;padding:12px 20px;border:0;border-radius:8px;background:#254e9c;color:white;font-weight:700;cursor:pointer}button:disabled{opacity:.65;cursor:wait}
#result{margin-top:22px;padding:18px;border-radius:10px;background:#f3f6fc;display:none}.label{font-size:1.2rem;font-weight:700}.small{font-size:.85rem;color:#617087}
.divider{display:flex;align-items:center;gap:12px;margin:22px 0;color:#78869a}.divider:before,.divider:after{content:'';height:1px;background:#e1e6ee;flex:1}input[type=file]{display:block;margin-top:10px;max-width:100%}.candidate{padding:14px 0;border-bottom:1px solid #e1e6ee}.candidate:last-child{border:0}.candidate p{margin:6px 0;color:#26364f;white-space:pre-wrap}
@media(max-width:600px){main{margin:0;padding:24px;border-radius:0;min-height:100vh}}
</style></head><body><main><div class="eyebrow">NLP · Research text analysis</div><h1>Scientific Limitation Auditor</h1>
<p>Paste a scientific passage to classify it as a limitation category or as no limitation. The model returns its predicted class and class probabilities.</p>
<form id="form"><label for="text"><b>Passage</b></label><p class="small">Up to 20,000 characters. Text is processed locally by this application.</p>
<textarea id="text" maxlength="20000" placeholder="Paste a passage from a scientific paper…" required></textarea><br><button id="submit">Analyze passage</button></form>
<div class="divider">or upload a PDF</div><form id="pdf-form"><label for="pdf"><b>Text-based PDF</b></label><p class="small">Selectable-text PDFs only. Scanned/image-only PDFs are not processed. Maximum 20 MB and 100 pages.</p><input id="pdf" type="file" accept="application/pdf,.pdf" required><button id="pdf-submit">Find likely limitation passages</button></form>
<section id="result" aria-live="polite"></section></main><script>
const form=document.querySelector('#form'),button=document.querySelector('#submit'),box=document.querySelector('#result');
form.addEventListener('submit',async e=>{e.preventDefault();button.disabled=true;button.textContent='Analyzing…';box.style.display='block';box.textContent='Running preprocessing and classification…';
try{const r=await fetch('/api/predict',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({text:document.querySelector('#text').value})});const d=await r.json();if(!r.ok)throw Error(d.error||'Request failed');
box.innerHTML='<div class="small">Predicted category</div><div class="label"></div><div class="small confidence"></div><hr><div class="small">Class probabilities</div><div class="scores"></div>';
box.querySelector('.label').textContent=d.prediction;box.querySelector('.confidence').textContent='Confidence: '+(100*d.confidence).toFixed(1)+'%';box.querySelector('.scores').textContent=Object.entries(d.probabilities).map(([k,v])=>k+': '+(100*v).toFixed(1)+'%').join(' · ');
box.scrollIntoView({behavior:'smooth',block:'nearest'});
}catch(err){box.textContent=err.message||'Could not reach the application.'}finally{button.disabled=false;button.textContent='Analyze passage'}});
const pdfForm=document.querySelector('#pdf-form'),pdfButton=document.querySelector('#pdf-submit');
pdfForm.addEventListener('submit',async e=>{e.preventDefault();const file=document.querySelector('#pdf').files[0];if(!file)return;pdfButton.disabled=true;pdfButton.textContent='Extracting and analyzing…';box.style.display='block';box.textContent='Reading PDF text and classifying passages…';
try{const body=new FormData();body.append('file',file);const r=await fetch('/api/analyze-pdf',{method:'POST',body});const d=await r.json();if(!r.ok)throw Error(d.error||'PDF analysis failed');
box.replaceChildren();const summary=document.createElement('div');summary.className='small';summary.textContent=`Analyzed ${d.passages_analyzed} passages from ${d.pages_processed} pages. ${d.limitation_passages.length} were predicted as limitations.`;box.append(summary);
if(!d.limitation_passages.length){const none=document.createElement('p');none.textContent='No passages were predicted as a limitation category. This does not guarantee the PDF contains no limitations.';box.append(none)}
for(const item of d.limitation_passages){const article=document.createElement('article');article.className='candidate';const heading=document.createElement('b');heading.textContent=`Page ${item.page} · ${item.prediction} · ${(100*item.confidence).toFixed(1)}% model score`;const passage=document.createElement('p');passage.textContent=item.text;article.append(heading,passage);box.append(article)}
}catch(err){box.textContent=err.message||'Could not analyze this PDF.'}finally{pdfButton.disabled=false;pdfButton.textContent='Find likely limitation passages'}});
</script></body></html>"""


def prepare_for_model(text: str) -> str:
    clean = normalize_text(text)
    analysis = remove_citation_artifacts(clean)
    doc = nlp(analysis)
    return " ".join(token.lemma_.lower() for token in doc if not token.is_space and not token.is_punct)


def pdf_passages(data: bytes) -> tuple[int, list[dict[str, object]]]:
    """Extract text blocks from a text-based PDF and split them into paragraphs."""
    try:
        document = pymupdf.open(stream=data, filetype="pdf")
    except (pymupdf.FileDataError, RuntimeError) as exc:
        raise ValueError("The uploaded file is not a readable PDF.") from exc
    with document:
        if document.page_count > MAX_PDF_PAGES:
            raise ValueError(f"PDFs must have {MAX_PDF_PAGES} pages or fewer.")
        passages: list[dict[str, object]] = []
        for page_number, page in enumerate(document, start=1):
            blocks = page.get_text("blocks")
            page_text = "\n\n".join(str(block[4]).strip() for block in blocks if str(block[4]).strip())
            for para in re.split(r"\n\s*\n|(?<=[.!?])\s+(?=[A-Z])", page_text):
                text = re.sub(r"\s+", " ", para).strip()
                if len(text.split()) >= 8:
                    passages.append({"page": page_number, "text": text})
        return document.page_count, passages


@app.get("/")
def home():
    return render_template_string(PAGE)


@app.get("/health")
def health():
    return jsonify(status="ok", model=MODEL_PATH.name, classes=classes)


@app.post("/api/predict")
def predict():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict) or not isinstance(payload.get("text"), str):
        return jsonify(error="Send a JSON object with a string field named 'text'."), 400
    raw = payload["text"]
    if not raw.strip():
        return jsonify(error="Text must not be empty."), 400
    if len(raw) > MAX_TEXT_CHARS:
        return jsonify(error=f"Text must be {MAX_TEXT_CHARS:,} characters or fewer."), 413
    lemma = prepare_for_model(raw)
    if not lemma:
        return jsonify(error="No words remained after text preprocessing."), 400
    probabilities = pipeline.predict_proba([lemma])[0]
    index = int(probabilities.argmax())
    return jsonify(prediction=str(classes[index]), confidence=float(probabilities[index]),
                   probabilities={str(label): float(prob) for label, prob in zip(classes, probabilities)},
                   processed_word_count=len(lemma.split()))


@app.post("/api/analyze-pdf")
def analyze_pdf():
    uploaded = request.files.get("file")
    if uploaded is None or not uploaded.filename:
        return jsonify(error="Choose a PDF file to upload."), 400
    if not uploaded.filename.lower().endswith(".pdf"):
        return jsonify(error="Upload a PDF file with a .pdf extension."), 400
    data = uploaded.stream.read(MAX_PDF_BYTES + 1)
    if len(data) > MAX_PDF_BYTES:
        return jsonify(error="PDF files must be 20 MB or smaller."), 413
    try:
        page_count, passages = pdf_passages(data)
    except ValueError as exc:
        return jsonify(error=str(exc)), 400
    if not passages:
        return jsonify(error="No selectable text passages were found. Scanned PDFs are not supported because OCR is not used."), 422

    prepared: list[str] = []
    retained: list[dict[str, object]] = []
    for passage in passages:
        lemma = prepare_for_model(str(passage["text"]))
        if lemma:
            prepared.append(lemma)
            retained.append(passage)
    if not prepared:
        return jsonify(error="No usable words were found after preprocessing."), 422

    probabilities = pipeline.predict_proba(prepared)
    predictions = pipeline.classes_[probabilities.argmax(axis=1)]
    results = []
    for passage, probs, prediction in zip(retained, probabilities, predictions):
        label = str(prediction)
        if label == NO_LIMITATION:
            continue
        confidence = float(probs.max())
        results.append({"page": int(passage["page"]), "text": str(passage["text"]),
                        "prediction": label, "confidence": confidence})
    results.sort(key=lambda item: item["confidence"], reverse=True)
    return jsonify(pages_processed=page_count, passages_analyzed=len(prepared),
                   limitation_passages=results)


@app.errorhandler(413)
def request_too_large(_error):
    return jsonify(error="Request body is too large."), 413


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", "5000")), debug=False)

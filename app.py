from flask import Flask, render_template, request
from PyPDF2 import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import os

app = Flask(__name__)

UPLOAD_FOLDER = "resumes"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

def extract_text(pdf_path):
    text = ""

    try:
        reader = PdfReader(pdf_path)

        for page in reader.pages:
            page_text = page.extract_text()

            if page_text:
                text += page_text

    except Exception as e:
        print(e)

    return text

@app.route("/", methods=["GET", "POST"])
def index():

    results = []

    if request.method == "POST":

        job_description = request.form["job_description"]

        uploaded_files = request.files.getlist("resumes")

        resume_texts = []

        resume_names = []

        for file in uploaded_files:

            filepath = os.path.join(
                app.config["UPLOAD_FOLDER"],
                file.filename
            )

            file.save(filepath)

            text = extract_text(filepath)

            resume_texts.append(text)

            resume_names.append(file.filename)

        documents = [job_description] + resume_texts

        tfidf = TfidfVectorizer(stop_words="english")

        matrix = tfidf.fit_transform(documents)

        scores = cosine_similarity(
            matrix[0:1],
            matrix[1:]
        )[0]

        for name, score in zip(resume_names, scores):

            results.append({
                "name": name,
                "score": round(score * 100, 2)
            })

        results = sorted(
            results,
            key=lambda x: x["score"],
            reverse=True
        )

    return render_template(
        "index.html",
        results=results
    )

if __name__ == "__main__":
    app.run(debug=True)
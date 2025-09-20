from flask import Flask, render_template, request, redirect, url_for, send_file
import cv2
import numpy as np
import pandas as pd
import os

app = Flask(__name__)
UPLOAD_FOLDER = "uploads"
RESULT_FILE = "omr_results.csv"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Example Answer Key (A=0, B=1, C=2, D=3)
answer_key = {0: 1, 1: 0, 2: 3, 3: 2, 4: 1}  # 5 questions

def evaluate_omr(image_path):
    img = cv2.imread(image_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    thresh = cv2.threshold(blur, 150, 255, cv2.THRESH_BINARY_INV)[1]

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    question_cnts = []

    for c in contours:
        (x, y, w, h) = cv2.boundingRect(c)
        aspect_ratio = w / float(h)
        if 20 <= w <= 50 and 20 <= h <= 50 and 0.9 <= aspect_ratio <= 1.1:
            question_cnts.append(c)

    question_cnts = sorted(question_cnts, key=lambda c: (cv2.boundingRect(c)[1], cv2.boundingRect(c)[0]))

    questions = len(answer_key)
    choices = 4
    score = 0
    results = []

    for q in range(questions):
        cnts = question_cnts[q * choices:(q + 1) * choices]
        cnts = sorted(cnts, key=lambda c: cv2.boundingRect(c)[0])

        bubbled = None
        for (j, c) in enumerate(cnts):
            mask = np.zeros(thresh.shape, dtype="uint8")
            cv2.drawContours(mask, [c], -1, 255, -1)
            total = cv2.countNonZero(cv2.bitwise_and(thresh, thresh, mask=mask))

            if bubbled is None or total > bubbled[0]:
                bubbled = (total, j)

        student_answer = bubbled[1]
        correct_answer = answer_key[q]

        if student_answer == correct_answer:
            score += 1
            results.append((q + 1, chr(65 + student_answer), "Correct"))
        else:
            results.append((q + 1, chr(65 + student_answer), "Wrong"))

    df = pd.DataFrame(results, columns=["Question", "Answer", "Result"])
    df.to_csv(RESULT_FILE, index=False)

    return score, questions, df

@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        if "file" not in request.files:
            return "No file uploaded", 400

        file = request.files["file"]
        if file.filename == "":
            return "Empty file", 400

        file_path = os.path.join(UPLOAD_FOLDER, file.filename)
        file.save(file_path)

        score, total, df = evaluate_omr(file_path)

        return render_template("result.html", score=score, total=total, tables=[df.to_html(classes='data')])

    return render_template("index.html")

@app.route("/download")
def download():
    return send_file(RESULT_FILE, as_attachment=True)

if __name__ == "__main__":
    app.run(debug=True)


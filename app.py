import base64

from flask import Flask, jsonify, render_template, request

from emotion import analyze

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 15 * 1024 * 1024


@app.get("/")
def index():
    return render_template("index.html")


@app.post("/api/analyze")
def analyze_route():
    f = request.files.get("image")
    if not f:
        return jsonify(error="Please upload an image."), 400
    try:
        faces, ann, heat, skin = analyze(f.read())
    except ValueError as e:
        return jsonify(error=str(e)), 422
    b64 = lambda b: "data:image/jpeg;base64," + base64.b64encode(b).decode()
    return jsonify(faces=faces, annotated=b64(ann), heatmap=b64(heat), skin=b64(skin))


if __name__ == "__main__":
    app.run(debug=False, port=5051)

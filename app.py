# app.py  (place in the root of the cloned alfazet/fuchs repo, next to coder.py)
# Install: uv add flask   (or: pip install flask)
# Run:     uv run app.py  (or: python app.py), then open http://127.0.0.1:5000

import io
import os
import tempfile

from flask import Flask, render_template_string, request, send_file, jsonify

from coder import encode_to_image, decode_from_image

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 25 * 1024 * 1024  # 25 MB upload limit

PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Fuchs</title>
<style>
  body { font-family: system-ui, sans-serif; max-width: 720px; margin: 2rem auto; padding: 0 1rem; }
  section { border: 1px solid #8884; border-radius: 8px; padding: 1rem 1.25rem; margin-bottom: 1.5rem; }
  textarea, input[type=number] { width: 100%; box-sizing: border-box; font: inherit; padding: .5rem; }
  button { font: inherit; padding: .5rem 1rem; cursor: pointer; }
  #dec-out, #enc-err, #dec-err { white-space: pre-wrap; word-break: break-word; }
  #dec-out { font-family: monospace; background: #8882; padding: .75rem; border-radius: 6px; display: none; }
  .err { color: #c0392b; }
  img { max-width: 100%; margin-top: 1rem; image-rendering: pixelated; background: #fff; }
  label { display: block; margin: .75rem 0 .25rem; }
</style>
</head>
<body>
<h1>Fuchs</h1>

<section>
  <h2>Decode a photo</h2>
  <form id="dec-form">
    <input type="file" id="dec-file" name="image" accept="image/*" required>
    <p><button type="submit">Decode</button></p>
  </form>
  <div id="dec-out"></div>
  <div id="dec-err" class="err"></div>
</section>

<section>
  <h2>Generate an image</h2>
  <form id="enc-form">
    <label for="enc-text">Text (ASCII only)</label>
    <textarea id="enc-text" name="text" rows="4" required></textarea>
    <label for="enc-width">Width in bits</label>
    <input type="number" id="enc-width" name="width" min="1" max="256" value="7" required>
    <p><button type="submit">Generate</button></p>
  </form>
  <div id="enc-err" class="err"></div>
  <img id="enc-img" alt="" hidden>
  <p><a id="enc-dl" href="#" download="fuchs.png" hidden>Download PNG</a></p>
</section>

<script>
document.getElementById("dec-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const out = document.getElementById("dec-out");
  const err = document.getElementById("dec-err");
  out.style.display = "none"; err.textContent = "";
  const res = await fetch("/api/decode", { method: "POST", body: new FormData(e.target) });
  const data = await res.json();
  if (res.ok) { out.textContent = data.text; out.style.display = "block"; }
  else { err.textContent = data.error; }
});

let lastUrl = null;
document.getElementById("enc-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const err = document.getElementById("enc-err");
  const img = document.getElementById("enc-img");
  const dl = document.getElementById("enc-dl");
  err.textContent = ""; img.hidden = true; dl.hidden = true;
  const res = await fetch("/api/encode", { method: "POST", body: new FormData(e.target) });
  if (!res.ok) { err.textContent = (await res.json()).error; return; }
  if (lastUrl) URL.revokeObjectURL(lastUrl);
  lastUrl = URL.createObjectURL(await res.blob());
  img.src = lastUrl; img.hidden = false;
  dl.href = lastUrl; dl.hidden = false;
});
</script>
</body>
</html>
"""


@app.get("/")
def index():
    return render_template_string(PAGE)


@app.post("/api/decode")
def api_decode():
    file = request.files.get("image")
    if file is None or file.filename == "":
        return jsonify(error="No image uploaded."), 400

    suffix = os.path.splitext(file.filename)[1].lower() or ".jpg"
    fd, path = tempfile.mkstemp(suffix=suffix)
    os.close(fd)
    try:
        file.save(path)
        text = decode_from_image(path)
    except Exception as exc:
        return jsonify(error=f"Could not decode image: {exc}"), 422
    finally:
        os.remove(path)

    return jsonify(text=text.rstrip("\x00"))


@app.post("/api/encode")
def api_encode():
    text = request.form.get("text", "")
    if not text:
        return jsonify(error="Text is empty."), 400
    if not text.isascii():
        return jsonify(error="Only ASCII characters are supported."), 400
    try:
        width = int(request.form.get("width", "7"))
    except ValueError:
        return jsonify(error="Width must be an integer."), 400
    if not 1 <= width <= 256:
        return jsonify(error="Width must be between 1 and 256."), 400

    fd, path = tempfile.mkstemp(suffix=".png")
    os.close(fd)
    try:
        encode_to_image(text, path, width)
        with open(path, "rb") as f:
            data = f.read()
    except Exception as exc:
        return jsonify(error=f"Could not generate image: {exc}"), 422
    finally:
        os.remove(path)

    return send_file(io.BytesIO(data), mimetype="image/png", download_name="fuchs.png")


if __name__ == "__main__":
    app.run(debug=True)

# app.py  (place in the root of the cloned alfazet/fuchs repo, next to coder.py)
# Install: uv add flask   (or: pip install flask)
# Run:     uv run app.py  (or: python app.py), then open http://127.0.0.1:5000
# Note: the in-page camera pop-up needs HTTPS or localhost. Over plain http on a
# phone, the "Take photo" button falls back to the phone's native camera app.

import io
import os
import tempfile

from flask import Flask, render_template_string, request, send_file, jsonify

from coder import encode_to_image, decode_from_image, DEFAULT_CODEC

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 25 * 1024 * 1024  # 25 MB upload limit

PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Fuchs</title>
<style>
  * { box-sizing: border-box; }
  body { font-family: system-ui, sans-serif; max-width: 720px; margin: 2rem auto; padding: 0 1rem 4rem; }
  h2 { margin: 0 0 .5rem; font-size: 1.1rem; }
  section { border: 1px solid #8884; border-radius: 8px; padding: 1rem 1.25rem; margin-bottom: 1.5rem; }
  [hidden] { display: none !important; }
  textarea, input[type=number], select {
    width: 100%; font: inherit; padding: .5rem;
    border: 1px solid #8886; border-radius: 6px; background: transparent; color: inherit;
  }
  input[type=file] { max-width: 100%; font: inherit; }
  button {
    font: inherit; padding: .5rem 1rem; cursor: pointer;
    border: 1px solid #8886; border-radius: 6px; background: #8881;
  }
  button:hover:not(:disabled) { background: #8883; }
  button:disabled { opacity: .6; cursor: progress; }
  label { display: block; margin: .75rem 0 .25rem; }
  .row { display: flex; gap: .5rem; flex-wrap: wrap; align-items: center; }
  .sep { color: #888; }
  #dec-form { min-width: 0; }
  .actions { display: flex; align-items: center; gap: .75rem; flex-wrap: wrap; margin: 1rem 0 0; }
  #dec-out, #enc-err, #dec-err { white-space: pre-wrap; word-break: break-word; }
  #dec-out { font-family: monospace; background: #8882; padding: .75rem; border-radius: 6px; margin-top: 1rem; }
  .err { color: #c0392b; }
  .stage {
    display: grid; place-items: center;
    margin-top: 1rem; padding: .75rem;
    min-height: 13rem; max-height: 60vh;
    border: 1px dashed #8886; border-radius: 8px; background: #8881;
  }
  .stage.compact { min-height: 8rem; max-height: 40vh; }
  .stage img {
    display: block; max-width: 100%; max-height: 55vh;
    background: #fff; image-rendering: pixelated; border-radius: 3px;
  }
  .stage.compact img { max-height: 200px; }
  .hint { color: #888; font-size: .9rem; }
  .stage img:not([hidden]) + .hint { display: none; }

  dialog { border: none; border-radius: 10px; padding: 0; width: min(95vw, 640px); }
  dialog::backdrop { background: #000a; }
  #cam-video { width: 100%; display: block; background: #000; max-height: 70vh; }
  #cam-bar { display: flex; gap: .5rem; justify-content: center; padding: .75rem; }
</style>
</head>
<body>
<h1>Fuchs</h1>

<section>
  <h2>Decode a photo</h2>
  <div class="row">
    <button type="button" id="cam-open">Take photo</button>
    <span class="sep">or</span>
    <form id="dec-form" class="row">
      <input type="file" id="dec-file" name="image" accept="image/*" required>
      <button type="submit">Decode</button>
    </form>
  </div>
  <label for="dec-codec">Error correction used to generate it</label>
  <select id="dec-codec">
    <option value="hamming" selected>Hamming (7,4)</option>
    <option value="none">None</option>
  </select>
  <input type="file" id="cam-fallback" accept="image/*" capture="environment" hidden>
  <div class="stage compact">
    <img id="dec-preview" alt="" hidden>
    <span class="hint">The photo you pick appears here.</span>
  </div>
  <div id="dec-out" hidden></div>
  <div id="dec-err" class="err"></div>
</section>

<section>
  <h2>Generate an image</h2>
  <form id="enc-form">
    <label for="enc-text">Text (ASCII only)</label>
    <textarea id="enc-text" name="text" rows="4" required></textarea>
    <label for="enc-width">Width in bits</label>
    <input type="number" id="enc-width" name="width" min="1" max="256" value="7" required>
    <label for="enc-codec">Error correction</label>
    <select id="enc-codec" name="codec">
      <option value="hamming" selected>Hamming (7,4)</option>
      <option value="none">None</option>
    </select>
    <div class="actions">
      <button type="submit" id="enc-go">Generate</button>
      <a id="enc-dl" href="#" download="fuchs.png" hidden>Download PNG</a>
    </div>
  </form>
  <div id="enc-err" class="err"></div>
  <div class="stage">
    <img id="enc-img" alt="Generated code" hidden>
    <span class="hint">The generated image appears here.</span>
  </div>
</section>

<dialog id="cam-dialog">
  <video id="cam-video" autoplay playsinline muted></video>
  <div id="cam-bar">
    <button type="button" id="cam-snap">Capture &amp; decode</button>
    <button type="button" id="cam-close">Cancel</button>
  </div>
</dialog>

<script>
const decOut = document.getElementById("dec-out");
const decErr = document.getElementById("dec-err");
const decPreview = document.getElementById("dec-preview");
const encBtn = document.getElementById("enc-go");
let previewUrl = null;

function showPreview(blob) {
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = URL.createObjectURL(blob);
  decPreview.src = previewUrl;
  decPreview.hidden = false;
}

async function decodeBlob(blob, name) {
  decOut.hidden = true; decErr.textContent = "";
  showPreview(blob);
  const fd = new FormData();
  fd.append("image", blob, name);
  fd.append("codec", document.getElementById("dec-codec").value);
  try {
    const res = await fetch("/api/decode", { method: "POST", body: fd });
    const data = await res.json();
    if (res.ok) { decOut.textContent = data.text; decOut.hidden = false; }
    else { decErr.textContent = data.error; }
  } catch (e) {
    decErr.textContent = "Upload failed: " + e;
  }
}

document.getElementById("dec-file").addEventListener("change", (e) => {
  const f = e.target.files[0];
  decErr.textContent = "";
  decOut.hidden = true;
  if (f) {
    showPreview(f);
  } else {
    decPreview.hidden = true;
    decPreview.removeAttribute("src");
    if (previewUrl) { URL.revokeObjectURL(previewUrl); previewUrl = null; }
  }
});

document.getElementById("dec-form").addEventListener("submit", (e) => {
  e.preventDefault();
  const f = document.getElementById("dec-file").files[0];
  if (f) decodeBlob(f, f.name);
});

// Camera pop-up (getUserMedia needs HTTPS or localhost; otherwise we fall back
// to the phone's native camera via <input capture>).
const dlg = document.getElementById("cam-dialog");
const video = document.getElementById("cam-video");
const fallback = document.getElementById("cam-fallback");
let stream = null;

function stopStream() {
  if (stream) { stream.getTracks().forEach((t) => t.stop()); stream = null; }
  video.srcObject = null;
}

document.getElementById("cam-open").addEventListener("click", async () => {
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    fallback.click();
    return;
  }
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: { ideal: "environment" }, width: { ideal: 1920 }, height: { ideal: 1080 } },
      audio: false,
    });
  } catch (e) {
    fallback.click();
    return;
  }
  video.srcObject = stream;
  dlg.showModal();
});

document.getElementById("cam-close").addEventListener("click", () => dlg.close());
dlg.addEventListener("close", stopStream);

document.getElementById("cam-snap").addEventListener("click", () => {
  if (!video.videoWidth) return;
  const canvas = document.createElement("canvas");
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
  canvas.getContext("2d").drawImage(video, 0, 0);
  canvas.toBlob((blob) => {
    dlg.close();
    if (blob) decodeBlob(blob, "photo.jpg");
  }, "image/jpeg", 0.95);
});

fallback.addEventListener("change", () => {
  const f = fallback.files[0];
  if (f) decodeBlob(f, f.name);
  fallback.value = "";
});

let lastUrl = null;
document.getElementById("enc-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const err = document.getElementById("enc-err");
  const img = document.getElementById("enc-img");
  const dl = document.getElementById("enc-dl");
  err.textContent = ""; img.hidden = true; dl.hidden = true;
  encBtn.disabled = true;
  const label = encBtn.textContent;
  encBtn.textContent = "Generating…";
  try {
    const res = await fetch("/api/encode", { method: "POST", body: new FormData(e.target) });
    if (!res.ok) { err.textContent = (await res.json()).error; return; }
    if (lastUrl) URL.revokeObjectURL(lastUrl);
    lastUrl = URL.createObjectURL(await res.blob());
    img.src = lastUrl; img.hidden = false;
    dl.href = lastUrl; dl.hidden = false;
  } catch (ex) {
    err.textContent = "Request failed: " + ex;
  } finally {
    encBtn.disabled = false;
    encBtn.textContent = label;
  }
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
        text = decode_from_image(path, codec=request.form.get("codec", DEFAULT_CODEC))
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
        encode_to_image(
            text, path, width, codec=request.form.get("codec", DEFAULT_CODEC)
        )
        with open(path, "rb") as f:
            data = f.read()
    except Exception as exc:
        return jsonify(error=f"Could not generate image: {exc}"), 422
    finally:
        os.remove(path)

    return send_file(io.BytesIO(data), mimetype="image/png", download_name="fuchs.png")


if __name__ == "__main__":
    app.run(debug=True)

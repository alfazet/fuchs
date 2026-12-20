import io
import logging
import os
import tempfile
import time

import cv2
from flask import Flask, jsonify, render_template, request, send_file
from PIL import Image, UnidentifiedImageError
from werkzeug.exceptions import HTTPException

from coder import CODECS, DEFAULT_CODEC, decode_from_image, encode_to_image

MAX_UPLOAD_BYTES = 25 * 1024 * 1024  # 25 MB
MAX_TEXT_LENGTH = 4096

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES
logging.basicConfig(level=logging.INFO)


def _get_codec():
    codec = (request.form.get("codec") or DEFAULT_CODEC).strip()
    if codec not in CODECS:
        return None
    return codec


@app.errorhandler(HTTPException)
def handle_http_exception(exc: HTTPException):
    if request.path.startswith("/api/"):
        return jsonify(error=exc.description), exc.code
    return exc


@app.get("/")
def index():
    return render_template("index.html")


@app.post("/api/decode")
def api_decode():
    file = request.files.get("image")
    if file is None or not file.filename:
        return jsonify(error="No image uploaded."), 400

    codec = _get_codec()
    if codec is None:
        return jsonify(error="Unsupported error correction codec."), 400

    with tempfile.TemporaryDirectory() as tmpdir:
        ts = int(time.time())
        path = os.path.join(tmpdir, f"upload-{ts}")
        file.save(path)

        if os.path.getsize(path) == 0:
            return jsonify(error="Uploaded file is empty."), 400

        try:
            with Image.open(path) as img:
                img.verify()
        except Image.DecompressionBombError:
            return jsonify(error="Image dimensions are too large."), 400
        except (UnidentifiedImageError, OSError):
            return jsonify(error="Uploaded file is not a valid image."), 400

        try:
            text = decode_from_image(path, codec=codec)
        except (ValueError, cv2.error):
            app.logger.info("Failed to decode uploaded image", exc_info=True)
            return jsonify(error="Could not decode a valid code from this image."), 422

    return jsonify(text=text.rstrip("\x00"))


@app.post("/api/encode")
def api_encode():
    text = request.form.get("text", "")
    if not text:
        return jsonify(error="Text is empty."), 400
    if len(text) > MAX_TEXT_LENGTH:
        return jsonify(error=f"Text must be at most {MAX_TEXT_LENGTH} characters."), 400
    if not text.isascii():
        return jsonify(error="Only ASCII characters are supported."), 400

    try:
        width = int(request.form.get("width", "7"))
    except ValueError:
        return jsonify(error="Width must be an integer."), 400
    if not 1 <= width <= 256:
        return jsonify(error="Width must be between 1 and 256."), 400

    codec = _get_codec()
    if codec is None:
        return jsonify(error="Unsupported error correction codec."), 400

    with tempfile.TemporaryDirectory() as tmpdir:
        ts = int(time.time())
        path = os.path.join(tmpdir, f"output-{ts}.png")
        try:
            encode_to_image(text, path, width, codec=codec)
        except ValueError:
            app.logger.info("Failed to encode text", exc_info=True)
            return jsonify(error="Could not generate image for the given input."), 422

        with open(path, "rb") as f:
            data = f.read()

    return send_file(io.BytesIO(data), mimetype="image/png")


if __name__ == "__main__":
    app.run(debug=os.environ.get("FLASK_DEBUG") == "1")

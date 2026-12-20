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
    encBtn.textContent = "Generating...";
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


"""Facial expression cue visualisation with classical image processing.

Pipeline: face detection (Haar) -> skin segmentation (YCrCb) -> region
localisation (eyes / brows / mouth) -> feature extraction (teeth,
mouth opening, brow-edge activity) -> annotated overlay + activity heatmap.

This does NOT train or run an emotion classifier. The final "hint" is a
transparent rule of thumb over the extracted cues.
"""
import cv2
import numpy as np

_C = cv2.data.haarcascades
FACE = cv2.CascadeClassifier(_C + "haarcascade_frontalface_default.xml")
EYE = cv2.CascadeClassifier(_C + "haarcascade_eye.xml")

CYAN, YELLOW, MAGENTA, GREEN = (255, 255, 0), (0, 230, 255), (255, 0, 255), (0, 255, 0)


def skin_mask(bgr):
    """Skin segmentation: threshold the Cr/Cb chroma channels."""
    ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    m = cv2.inRange(ycrcb, (0, 133, 77), (255, 173, 127))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
    return cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)


def edge_energy(gray):
    """Gradient magnitude (Sobel) — where facial muscles create creases/edges."""
    g = cv2.GaussianBlur(gray, (3, 3), 0)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    return cv2.magnitude(gx, gy)


def _box(x, y, w, h, fx, fy, fw, fh):
    """Sub-box given as fractions of the face box."""
    return (int(x + fx * w), int(y + fy * h), int(fw * w), int(fh * h))


def _crop(img, b):
    x, y, w, h = b
    return img[max(y, 0):y + h, max(x, 0):x + w]


def analyze_face(gray, clahe, bgr, edges, face):
    x, y, w, h = face
    fg = clahe.apply(gray[y:y + h, x:x + w])

    # --- Eyes: cascade inside the upper half of the face; geometric fallback.
    up = fg[: int(h * 0.6)]
    found = EYE.detectMultiScale(up, 1.1, 6, minSize=(max(w // 10, 12),) * 2)
    eyes = [(x + ex, y + ey, ew, eh) for ex, ey, ew, eh in found if ey + eh / 2 < h * 0.5]
    eyes = sorted(eyes, key=lambda e: -e[2] * e[3])[:2]
    eyes_found = len(eyes)
    if eyes_found < 2:
        eyes = [_box(x, y, w, h, 0.12, 0.22, 0.34, 0.22), _box(x, y, w, h, 0.54, 0.22, 0.34, 0.22)]

    # Brows sit directly above each eye box (anchoring to the eyes avoids the hairline).
    brows = [(ex - int(0.1 * ew), ey - int(0.75 * eh), int(1.2 * ew), int(0.85 * eh)) for ex, ey, ew, eh in eyes]
    mouth = _box(x, y, w, h, 0.22, 0.64, 0.56, 0.30)

    # --- Mouth: teeth + opening from the central mouth strip.
    # Teeth are far less saturated than the person's own skin, so compare to a cheek
    # reference instead of using absolute brightness (which also matches pale skin).
    mx, my, mw, mh = _box(x, y, w, h, 0.30, 0.66, 0.40, 0.24)
    mg = gray[my:my + mh, mx:mx + mw]
    hsv_face = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    cheek = _crop(hsv_face, _box(x, y, w, h, 0.15, 0.50, 0.70, 0.12)).reshape(-1, 3)
    cheek_v, cheek_s = float(np.median(cheek[:, 2])), float(np.median(cheek[:, 1]))
    m = hsv_face[my:my + mh, mx:mx + mw].reshape(-1, 3)
    teeth = float(np.mean((m[:, 1] < cheek_s * 0.45) & (m[:, 2] >= cheek_v * 0.95)))
    face_med = float(np.median(gray[y:y + h, x:x + w]))
    mouth_open = float(np.mean(mg < face_med * 0.45))  # open-mouth cavity is much darker than skin

    # --- Brow region edge activity relative to the cheek baseline.
    base = float(np.mean(_crop(edges, _box(x, y, w, h, 0.2, 0.5, 0.6, 0.12)))) + 1e-6
    brow_act = float(np.mean([np.mean(_crop(edges, b)) for b in brows])) / base

    # --- Transparent rule-of-thumb hint (NOT a trained classifier).
    if teeth > 0.03:
        hint = "Happy-like (teeth visible → likely smiling)"
    elif mouth_open > 0.18:
        hint = "Mouth open (surprise-like, or speaking)"
    else:
        hint = "Neutral-like (no teeth / open-mouth cue; a closed-mouth smile would also read this way)"

    return {
        "cues": {
            "eyes_detected": eyes_found,
            "mouth_open_score": round(mouth_open, 2),
            "teeth_visible_pct": round(100 * teeth, 1),
            "brow_activity": round(brow_act, 2),
        },
        "hint": hint,
    }, {"eyes": eyes, "brows": brows, "mouth": mouth}


def analyze(image_bytes, max_faces=4):
    bgr = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("Could not decode image.")
    s = 1000.0 / max(bgr.shape[:2])
    if s < 1:
        bgr = cv2.resize(bgr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(2.0, (8, 8))
    faces = FACE.detectMultiScale(clahe.apply(gray), 1.1, 6, minSize=(int(min(gray.shape) * 0.12),) * 2)
    if len(faces) == 0:
        raise ValueError("No face detected. Use a clear, front-facing photo.")
    faces = sorted(faces, key=lambda f: -f[2] * f[3])[:max_faces]

    edges = edge_energy(gray)
    skin = skin_mask(bgr)

    # Heatmap: edge energy restricted to the detected faces.
    face_zone = np.zeros(gray.shape, np.uint8)
    for x, y, w, h in faces:
        cv2.ellipse(face_zone, (x + w // 2, y + h // 2), (int(w * 0.55), int(h * 0.62)), 0, 0, 360, 255, -1)
    norm = np.clip(edges / (np.percentile(edges[face_zone > 0], 98) + 1e-6), 0, 1)
    heat = cv2.applyColorMap((norm * 255).astype(np.uint8), cv2.COLORMAP_JET)
    heat_img = np.where(face_zone[..., None] > 0, cv2.addWeighted(bgr, 0.35, heat, 0.65, 0), (bgr * 0.45).astype(np.uint8))

    ann = bgr.copy()
    results = []
    for i, f in enumerate(faces):
        info, regs = analyze_face(gray, clahe, bgr, edges, tuple(int(v) for v in f))
        x, y, w, h = (int(v) for v in f)
        for img in (ann, heat_img):
            cv2.rectangle(img, (x, y), (x + w, y + h), GREEN, 2)
            for e in regs["eyes"]: cv2.rectangle(img, e[:2], (e[0] + e[2], e[1] + e[3]), CYAN, 2)
            for b in regs["brows"]: cv2.rectangle(img, b[:2], (b[0] + b[2], b[1] + b[3]), YELLOW, 1)
            m = regs["mouth"]; cv2.rectangle(img, m[:2], (m[0] + m[2], m[1] + m[3]), MAGENTA, 2)
        cv2.putText(ann, f"#{i + 1}", (x, max(y - 8, 14)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, GREEN, 2)
        results.append({"face": i + 1, **info})

    skin_vis = cv2.bitwise_and(bgr, bgr, mask=skin)
    enc = lambda im: cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tobytes()
    return results, enc(ann), enc(heat_img), enc(skin_vis)

import cv2
import numpy as np

CONDITIONS = ["Auto-detect", "Normal LED light", "UV light", "Nile Red + blue light"]


def resize_image(image, target_w=1000):
    h, w = image.shape[:2]
    if w <= target_w:
        return image
    s = target_w / w
    return cv2.resize(image, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)


def guess_condition(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if np.median(gray) > 100:
        return "Normal LED light"
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    v = hsv[:, :, 2]
    cut = np.percentile(v, 99)
    bright = v >= max(cut, 40)
    sat = float(hsv[:, :, 1][bright].mean()) if bright.any() else 0.0
    return "Nile Red + blue light" if sat > 90 else "UV light"


def signal_map(image, condition, use_clahe, s_min, hue_filter, h_low, h_high):
    h, w = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if use_clahe:
        gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    k = max(15, int(w * 0.04)) | 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))

    if condition == "Normal LED light":
        base = cv2.GaussianBlur(gray, (3, 3), 0)
        sig = cv2.morphologyEx(base, cv2.MORPH_BLACKHAT, kernel)
    elif condition == "UV light":
        base = cv2.GaussianBlur(gray, (3, 3), 0)
        sig = cv2.morphologyEx(base, cv2.MORPH_TOPHAT, kernel)
    else:
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        glow = hsv[:, :, 2].copy()
        glow[hsv[:, :, 1] < s_min] = 0
        if hue_filter:
            hh = hsv[:, :, 0]
            ok = (hh >= h_low) & (hh <= h_high)
            glow[~ok] = 0
        glow = cv2.GaussianBlur(glow, (3, 3), 0)
        sig = cv2.morphologyEx(glow, cv2.MORPH_TOPHAT, kernel)
    return sig


def make_mask(sig, sensitivity):
    s = sig.astype(np.float32)
    med = float(np.median(s))
    mad = float(np.median(np.abs(s - med)))
    sigma = max(1.4826 * mad, 2.0)
    k = 11.0 - sensitivity
    thr = max(med + k * sigma, 10.0)
    mask = (s > thr).astype(np.uint8) * 255
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, ker)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, ker)
    return mask, thr


def detect_particles(image, condition, sensitivity=5, min_area=12, max_area=4000,
                     use_clahe=False, s_min=60, hue_filter=False, h_low=0, h_high=179):
    used = guess_condition(image) if condition == "Auto-detect" else condition
    sig = signal_map(image, used, use_clahe, s_min, hue_filter, h_low, h_high)
    mask, thr = make_mask(sig, sensitivity)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    rows = []
    for c in contours:
        area = cv2.contourArea(c)
        if not (min_area <= area <= max_area):
            continue
        x, y, bw, bh = cv2.boundingRect(c)
        roi = np.zeros((bh, bw), np.uint8)
        cv2.drawContours(roi, [c], -1, 255, -1, offset=(-x, -y))
        contrast = float(sig[y:y + bh, x:x + bw][roi > 0].mean())
        (_, _), (rw, rh), _ = cv2.minAreaRect(c)
        long_side, short_side = max(rw, rh), max(min(rw, rh), 1.0)
        aspect = long_side / short_side
        shape = "Fibre-like" if aspect >= 3.0 and long_side >= 12 else "Fragment/round-like"
        rows.append({"Area_pixels": round(area, 1), "X": x, "Y": y, "Width": bw,
                     "Height": bh, "Contrast": round(contrast, 1),
                     "Aspect_ratio": round(aspect, 2), "Shape_hint": shape})
    rows.sort(key=lambda r: (r["Y"], r["X"]))
    for i, r in enumerate(rows, 1):
        r["Particle"] = i
    result = image.copy()
    for r in rows:
        col = (0, 0, 255)
        cv2.rectangle(result, (r["X"], r["Y"]), (r["X"] + r["Width"], r["Y"] + r["Height"]), col, 2)
        cv2.putText(result, str(r["Particle"]), (r["X"], max(r["Y"] - 4, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1)
    return {"condition_used": used, "mask": mask, "result": result, "rows": rows, "thr": thr}


def count_blank_particles(blank_image, condition, sensitivity, min_area, max_area,
                          use_clahe, s_min, hue_filter, h_low, h_high):
    blank_image = resize_image(blank_image, 1000)
    res = detect_particles(blank_image, condition, sensitivity, min_area, max_area,
                           use_clahe, s_min, hue_filter, h_low, h_high)
    return len(res["rows"]), res["result"]


import streamlit as st
import pandas as pd
from datetime import datetime


def show_image(img, caption):
    try:
        st.image(img, caption=caption, width="stretch")
    except TypeError:
        st.image(img, caption=caption, use_container_width=True)


st.set_page_config(
    page_title="Microplastic Screening Detector",
    page_icon="🔬",
    layout="wide"
)

st.title("🔬 Microplastic Screening Detector")
st.caption(
    "Image-based screening of suspected particles in water samples "
    "under LED, UV and Nile Red + blue light conditions."
)

st.warning(
    "⚠️ This software identifies **suspected particles**, not confirmed microplastics. "
    "Minerals, dust, bubbles, fibres and other natural or organic particles may also appear as suspected particles. "
    "The software does not confirm that a particle is plastic. "
    "Final confirmation requires laboratory methods such as FTIR or Raman spectroscopy."
)

with st.expander("🔬 How this software works"):
    st.markdown("""
    1. Choose the lighting condition.
    2. Upload or capture the microscope image.
    3. The software changes the image to grey.
    4. It creates a black-and-white detection mask.
    5. It finds the shape of each white spot.
    6. It marks suspected particles with red boxes.
    7. It gives a CSV report and result image.
    """)

st.sidebar.title("🔬 Microplastic Detector")
st.sidebar.caption("Science working model")

st.sidebar.header("🧪 Sample Information")
sample_type = st.sidebar.selectbox(
    "Water sample type",
    ["Tap water", "Bottled water", "Pond water", "Sea water", "Other"]
)
sample_location = st.sidebar.text_input("Sample location", placeholder="e.g. Ratnagiri")

st.sidebar.header("📷 Image Source")
input_method = st.sidebar.radio(
    "How do you want to give the image?",
    ["Upload existing image", "Take photo using camera"]
)

st.sidebar.header("💡 Lighting and Detection")
condition = st.sidebar.selectbox(
    "Lighting condition",
    CONDITIONS,
    help="Choose the light used for the photo. Auto-detect is a guess; choose manually for best results."
)
sensitivity = st.sidebar.slider(
    "Sensitivity", 1, 10, 5,
    help="Higher = finds fainter particles (may add noise). Lower = only strong particles."
)
min_area = st.sidebar.slider("Minimum particle area (pixels)", 3, 300, 12)
max_area = st.sidebar.slider("Maximum particle area (pixels)", 100, 20000, 4000)
use_clahe = st.sidebar.checkbox("Improve contrast (for faint images)", value=False)

st.sidebar.header("🧪 Blank Control")
use_blank = st.sidebar.checkbox("Use blank control (recommended)", value=True)
blank_file = st.sidebar.file_uploader(
    "Upload blank/distilled water image",
    type=["jpg", "jpeg", "png"],
    key="blank"
)

with st.sidebar.expander("⚙️ Advanced (Nile Red + blue light)"):
    s_min = st.slider("Minimum colour saturation", 0, 255, 60,
                      help="Ignores white glare and grey dust. Raise it if too many white spots are marked.")
    hue_filter = st.checkbox("Use colour (hue) filter", value=False)
    h_low = st.slider("Hue low", 0, 179, 0)
    h_high = st.slider("Hue high", 0, 179, 179)

if input_method == "Upload existing image":
    uploaded = st.file_uploader("Upload microscope image", type=["jpg", "jpeg", "png"])
else:
    uploaded = st.camera_input("Take a photo with camera or USB microscope")

if uploaded is None:
    st.info("Upload an image or take a photo to start. The result updates automatically when you change a setting.")
    st.markdown("""
    ### How to use
    1. Choose the lighting condition of your photo.
    2. Upload or capture the image.
    3. Adjust Sensitivity and particle area until the red boxes match the real particles.
    4. Download the CSV report and result image.
    """)
    st.stop()

data = np.asarray(bytearray(uploaded.getvalue()), dtype=np.uint8)
image = cv2.imdecode(data, cv2.IMREAD_COLOR)
if image is None:
    st.error("Could not read this image. Please use a valid JPG or PNG file.")
    st.stop()

image = resize_image(image, 1000)
analysis_time = datetime.now().strftime("%d-%m-%Y %H:%M")
res = detect_particles(image, condition, sensitivity, min_area, max_area,
                       use_clahe, s_min, hue_filter, h_low, h_high)
rows = res["rows"]
df = pd.DataFrame(rows)

blank_count = 0
blank_result = None

if use_blank and blank_file is not None:
    blank_data = np.asarray(bytearray(blank_file.getvalue()), dtype=np.uint8)
    blank_image = cv2.imdecode(blank_data, cv2.IMREAD_COLOR)
    if blank_image is None:
        st.error("Could not read blank control image.")
    else:
        blank_count, blank_result = count_blank_particles(
            blank_image, condition, sensitivity, min_area, max_area,
            use_clahe, s_min, hue_filter, h_low, h_high
        )

extra_count = max(0, len(rows) - blank_count)

if condition == "Auto-detect":
    st.info(f"Auto-detect chose: {res['condition_used']}. If this is wrong, select the correct lighting in the sidebar.")

st.subheader("📊 Screening Result")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Suspected particles", len(rows))
c2.metric("Blank particles", blank_count)
c3.metric("Extra suspected particles", extra_count)
c4.metric("Lighting used", res["condition_used"])

if extra_count == 0:
    st.success("No extra suspected particles compared with blank control. Sample looks clean by this screening method.")
elif extra_count <= 2:
    st.info("Very few extra suspected particles compared with blank control.")
else:
    st.warning("Extra suspected particles detected compared with blank control.")

t1, t2, t3 = st.tabs(["🖼️ Detected Image", "🧩 Detection Mask", "📋 Particle Report"])

with t1:
    show_image(cv2.cvtColor(res["result"], cv2.COLOR_BGR2RGB),
               "Suspected particles marked with red boxes")

with t2:
    show_image(res["mask"],
               "White areas are what the software treated as particles")

with t3:
    if rows:
        cols = ["Particle", "Shape_hint", "Area_pixels", "Aspect_ratio", "Contrast", "X", "Y", "Width", "Height"]
        st.dataframe(df[cols], hide_index=True)
        st.bar_chart(df.set_index("Particle")[["Area_pixels"]])
    else:
        st.info("No suspected particles found. Try a higher Sensitivity, a smaller minimum area, or check the lighting condition.")

if rows:
    rep = df.copy()
    rep.insert(0, "Sample_type", sample_type)
    rep.insert(1, "Location", sample_location or "Not provided")
    rep.insert(2, "Lighting", res["condition_used"])
    rep.insert(3, "Sensitivity", sensitivity)
    rep.insert(4, "Analysis_time", analysis_time)
    st.download_button("Download particle report (CSV)", rep.to_csv(index=False).encode("utf-8"),
                       "particle_report.csv", "text/csv")

ok1, enc1 = cv2.imencode(".jpg", res["result"])
ok2, enc2 = cv2.imencode(".jpg", res["mask"])
d1, d2 = st.columns(2)
if ok1:
    d1.download_button("🖼️ Download result image", enc1.tobytes(), "microplastic_result.jpg", "image/jpeg")
if ok2:
    d2.download_button("🧩 Download mask image", enc2.tobytes(), "detection_mask.jpg", "image/jpeg")

st.warning(
    "⚠️ These are suspected particles from image-based screening. "
    "Minerals, dust, bubbles, fibres and other natural or organic particles may also be marked. "
    "This software does not confirm plastic. "
    "Confirmation requires FTIR or Raman spectroscopy."
)

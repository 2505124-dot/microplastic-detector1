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
        rows.append({"Area_pixels": round(area, 1), "X": x, "Y": y, "Width": bw,
                     "Height": bh, "Contrast": round(contrast, 1),
                     "Aspect_ratio": round(aspect, 2)})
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


def show_single_result(res, title):
    st.subheader(title)
    c1, c2 = st.columns(2)
    c1.metric("Suspected particles", len(res["rows"]))
    c2.metric("Lighting used", res["condition_used"])

    t1, t2, t3 = st.tabs(["🖼️ Detected Image", "🧩 Detection Mask", "📋 Particle Report"])

    with t1:
        show_image(cv2.cvtColor(res["result"], cv2.COLOR_BGR2RGB),
                   "Suspected particles marked with red boxes")

    with t2:
        show_image(res["mask"],
                   "White areas are what the software treated as particles")

    with t3:
        if res["rows"]:
            df = pd.DataFrame(res["rows"])
            cols = ["Particle", "Area_pixels", "Aspect_ratio", "Contrast", "X", "Y", "Width", "Height"]
            st.dataframe(df[cols], hide_index=True)
            st.bar_chart(df.set_index("Particle")[["Area_pixels"]])
        else:
            st.info("No suspected particles found. Try a higher Sensitivity, a smaller minimum area, or check the lighting condition.")


def compare_before_after(before_res, after_res):
    before_count = len(before_res["rows"])
    after_count = len(after_res["rows"])

    if before_count > 0:
        efficiency = ((before_count - after_count) / before_count) * 100
    else:
        efficiency = 0.0

    return before_count, after_count, efficiency


import streamlit as st
import pandas as pd
from datetime import datetime


def show_image(img, caption):
    try:
        st.image(img, caption=caption, width="stretch")
    except TypeError:
        st.image(img, caption=caption, use_container_width=True)


st.set_page_config(
    page_title="Microplastic Detection System",
    page_icon="🔬",
    layout="wide"
)

st.title("🔬 Microplastic Detection System")
st.caption(
    "Detect suspected particles in water samples using LED, UV and Nile Red + blue light."
)

with st.expander("🔬 How this software works"):
    st.markdown("""
    1. Choose the lighting condition.
    2. Upload or capture the BEFORE filtration image.
    3. Check the BEFORE result.
    4. Upload or capture the AFTER filtration image.
    5. Check the AFTER result.
    6. When both images are available, check the final comparison and filtration efficiency.
    """)

st.sidebar.title("🔬 Microplastic Detector")
st.sidebar.caption("Science working model")

st.sidebar.header("🧪 Sample Information")
sample_type = st.sidebar.selectbox(
    "Water sample type",
    ["Tap water", "Bottled water", "Pond water", "Sea water", "Other"]
)
sample_location = st.sidebar.text_input("Sample location", placeholder="e.g. Ratnagiri")

st.sidebar.header("💡 Detection Settings")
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

with st.sidebar.expander("⚙️ Advanced (Nile Red + blue light)"):
    s_min = st.slider("Minimum colour saturation", 0, 255, 60,
                      help="Ignores white glare and grey dust. Raise it if too many white spots are marked.")
    hue_filter = st.checkbox("Use colour (hue) filter", value=False)
    h_low = st.slider("Hue low", 0, 179, 0)
    h_high = st.slider("Hue high", 0, 179, 179)

st.sidebar.header("🔬 Filtration Test")
input_method = st.sidebar.radio(
    "How do you want to give the image?",
    ["Upload existing image", "Take photo using camera"]
)

st.subheader("🔬 Filtration Test")
st.caption("Check BEFORE and AFTER filtration images one by one. When both are available, the final comparison is shown.")

f_up1, f_up2 = st.columns(2)

if input_method == "Upload existing image":
    before_file = f_up1.file_uploader(
        "Upload BEFORE filtration image",
        type=["jpg", "jpeg", "png"],
        key="before"
    )
    after_file = f_up2.file_uploader(
        "Upload AFTER filtration image",
        type=["jpg", "jpeg", "png"],
        key="after"
    )
else:
    before_file = f_up1.camera_input("Take BEFORE filtration photo")
    after_file = f_up2.camera_input("Take AFTER filtration photo")

analysis_time = datetime.now().strftime("%d-%m-%Y %H:%M")

before_res = None
after_res = None

if before_file is not None:
    before_data = np.asarray(bytearray(before_file.getvalue()), dtype=np.uint8)
    before_image = cv2.imdecode(before_data, cv2.IMREAD_COLOR)
    if before_image is None:
        st.error("Could not read BEFORE filtration image. Please use a valid JPG or PNG file.")
    else:
        before_image = resize_image(before_image, 1000)
        before_res = detect_particles(before_image, condition, sensitivity, min_area, max_area,
                                      use_clahe, s_min, hue_filter, h_low, h_high)
        show_single_result(before_res, "🧪 BEFORE Filtration Result")

if after_file is not None:
    after_data = np.asarray(bytearray(after_file.getvalue()), dtype=np.uint8)
    after_image = cv2.imdecode(after_data, cv2.IMREAD_COLOR)
    if after_image is None:
        st.error("Could not read AFTER filtration image. Please use a valid JPG or PNG file.")
    else:
        after_image = resize_image(after_image, 1000)
        after_res = detect_particles(after_image, condition, sensitivity, min_area, max_area,
                                     use_clahe, s_min, hue_filter, h_low, h_high)
        show_single_result(after_res, "🧪 AFTER Filtration Result")

if before_res is not None and after_res is not None:
    before_count, after_count, efficiency = compare_before_after(before_res, after_res)

    st.subheader("🧪 Final Filtration Comparison")

    c1, c2, c3 = st.columns(3)
    c1.metric("Before filtration", before_count)
    c2.metric("After filtration", after_count)
    c3.metric("Filtration efficiency", f"{efficiency:.1f}%")

    if efficiency >= 80:
        st.success("High removal of suspected particles after filtration.")
    elif efficiency >= 50:
        st.info("Moderate removal of suspected particles after filtration.")
    else:
        st.warning("Low removal of suspected particles after filtration.")

    f1, f2, f3 = st.tabs(["🖼️ Before Filtration", "🖼️ After Filtration", "📋 Final Report"])

    with f1:
        show_image(cv2.cvtColor(before_res["result"], cv2.COLOR_BGR2RGB),
                   "Before filtration: suspected particles marked with red boxes")

    with f2:
        show_image(cv2.cvtColor(after_res["result"], cv2.COLOR_BGR2RGB),
                   "After filtration: suspected particles marked with red boxes")

    with f3:
        filt_df = pd.DataFrame({
            "Stage": ["Before filtration", "After filtration"],
            "Suspected particles": [before_count, after_count]
        })
        st.dataframe(filt_df, hide_index=True)
        st.bar_chart(filt_df.set_index("Stage"))

    st.download_button(
        "📄 Download final filtration report (CSV)",
        filt_df.to_csv(index=False).encode("utf-8"),
        "final_filtration_report.csv",
        "text/csv"
    )

    ok1, enc1 = cv2.imencode(".jpg", before_res["result"])
    ok2, enc2 = cv2.imencode(".jpg", after_res["result"])
    d1, d2 = st.columns(2)
    if ok1:
        d1.download_button("🖼️ Download before result image", enc1.tobytes(), "before_filtration_result.jpg", "image/jpeg")
    if ok2:
        d2.download_button("🖼️ Download after result image", enc2.tobytes(), "after_filtration_result.jpg", "image/jpeg")

if before_res is None and after_res is None:
    st.info("Upload or capture the BEFORE filtration image first. Then upload or capture the AFTER filtration image.")

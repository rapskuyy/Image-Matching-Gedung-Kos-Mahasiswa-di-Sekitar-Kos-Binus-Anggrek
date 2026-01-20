import streamlit as st
import cv2
import os
import numpy as np
from PIL import Image

TRAIN_PATH = './dataset/train/'
TEST_PATH = './dataset/test/'

st.set_page_config(
    page_title="Image Matching Gedung Kos BINUS",
    layout="wide"
)

def preprocess(img, use_roi=False):
    img = cv2.resize(img, (1000, 750))
    if use_roi:
        h, w, _ = img.shape
        img = img[int(h * 0.25):int(h * 0.95), int(w * 0.20):int(w * 0.80)]
    
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray = clahe.apply(gray)
    blur = cv2.bilateralFilter(gray, 9, 75, 75)
    edges = cv2.Canny(blur, 50, 150)
    kernel = np.ones((3, 3), np.uint8)
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=1)
    edges = cv2.dilate(edges, kernel, iterations=1)
    
    return edges, img

def extract_features(img):
    fast = cv2.FastFeatureDetector_create(
        threshold=60,
        nonmaxSuppression=True
    )
    kp = fast.detect(img, None)
    orb = cv2.ORB_create(
        nfeatures=2000,
        scaleFactor=1.2,
        nlevels=8,
        edgeThreshold=20,
        firstLevel=0,
        WTA_K=2,
        patchSize=31
    )
    if len(kp) == 0:
        return [], None
    kp, desc = orb.compute(img, kp)

    return kp, desc

def train_model():
    train_data = {}

    for label in os.listdir(TRAIN_PATH):
        class_path = os.path.join(TRAIN_PATH, label)
        if not os.path.isdir(class_path):
            continue
        class_samples = []
        for file in os.listdir(class_path):
            img_path = os.path.join(class_path, file)
            img = cv2.imread(img_path)
            if img is None:
                continue
            feature_img, roi_img = preprocess(img, use_roi=True)
            kp, desc = extract_features(feature_img)
            if desc is not None and len(kp) > 0:
                class_samples.append((roi_img, kp, desc))
        if class_samples:
            train_data[label] = class_samples

    return train_data

def match_image(img, train_data, use_roi=False, top_n=3):
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    feature_test, roi_test = preprocess(img, use_roi=use_roi)
    kp_test, desc_test = extract_features(feature_test)

    if desc_test is None or len(kp_test) == 0:
        return [], None

    class_scores = {}
    best_debug = {}

    MIN_MATCH_COUNT = 10
    MIN_INLIERS = 15
    MIN_INLIER_RATIO = 0.4

    for label, samples in train_data.items():
        total_inliers = 0
        best_inliers_for_label = 0
        best_match_info = None
        for train_roi, kp_train, desc_train in samples:
            if desc_train is None or len(kp_train) == 0:
                continue
            try:
                matches = bf.knnMatch(desc_test, desc_train, k=2)
            except Exception:
                continue

            good = []
            for m_n in matches:
                if len(m_n) == 2:
                    m, n = m_n
                    if m.distance < 0.8 * n.distance:
                        good.append(m)
            if len(good) < MIN_MATCH_COUNT:
                continue
            src_pts = np.float32([kp_test[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
            dst_pts = np.float32([kp_train[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
            if len(src_pts) < 4:
                continue
            M, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 2.0)
            if M is None or mask is None:
                continue

            inliers = int(mask.sum())
            inlier_ratio = inliers / len(good)
            if inliers >= MIN_INLIERS and inlier_ratio >= MIN_INLIER_RATIO:
                total_inliers += inliers
                if inliers > best_inliers_for_label:
                    best_inliers_for_label = inliers
                    inlier_matches = [good[i] for i in range(len(good)) if mask[i]]
                    best_match_info = (inlier_matches, train_roi, kp_train)
        if total_inliers > 0:
            class_scores[label] = total_inliers
            if best_match_info:
                best_debug[label] = best_match_info

    sorted_results = sorted(class_scores.items(), key=lambda x: x[1], reverse=True)
    top_matches = []
    for label, score in sorted_results[:top_n]:
        if label in best_debug:
            matches, train_roi, kp_train = best_debug[label]
            top_matches.append((label, score, matches, train_roi, kp_train))

    best_vis = None
    if top_matches:
        label, score, matches, train_roi, kp_train = top_matches[0]
        best_vis = cv2.drawMatches(
            roi_test, kp_test,
            train_roi, kp_train,
            matches[:30],
            None,
            flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
        )

    return top_matches, best_vis

# STREAMLIT APP
st.title("Image Matching Gedung Kos Mahasiswa Sekitar BINUS Anggrek")
menu = st.sidebar.radio(
    "Menu",
    ["Train & Test Model", "Prediction (Upload Image)"]
)
if "model" not in st.session_state:
    st.session_state.model = None

if menu == "Train & Test Model":
    st.header("Train & Test Model")
    if st.button("Train Model"):
        if not os.path.exists(TRAIN_PATH):
            st.error(f"Training path '{TRAIN_PATH}' not found!")
        else:
            with st.spinner("Training model..."):
                st.session_state.model = train_model()
            st.success("Model berhasil dilatih!")
    if st.session_state.model is not None:
        total, correct = 0, 0
        if not os.path.exists(TEST_PATH):
            st.error(f"Test path '{TEST_PATH}' not found!")
        else:
            for actual_label in os.listdir(TEST_PATH):
                class_path = os.path.join(TEST_PATH, actual_label)
                if not os.path.isdir(class_path):
                    continue
                for file in os.listdir(class_path):
                    img_path = os.path.join(class_path, file)
                    img = cv2.imread(img_path)
                    if img is None:
                        continue
                    top_matches, vis = match_image(img, st.session_state.model, use_roi=True, top_n=1)

                    pred = top_matches[0][0] if top_matches else None
                    score = top_matches[0][1] if top_matches else 0

                    total += 1
                    if pred == actual_label:
                        correct += 1
                    st.subheader(file)
                    st.write(f"Actual: **{actual_label}**")
                    st.write(f"Predicted: **{pred}** | Inlier Score: {score}")
                    if vis is not None:
                        st.image(vis, channels="BGR", caption="Feature Matches")

            acc = (correct / total) * 100 if total else 0
            st.success(f"Akurasi Akhir: {acc:.2f}% ({correct}/{total})")

if menu == "Prediction (Upload Image)":
    st.header("Prediksi Gedung Kos (Foto Original)")
    if st.session_state.model is None:
        st.warning("Silakan train model terlebih dahulu di menu 'Train & Test Model'")
    else:
        uploaded_file = st.file_uploader(
            "Upload foto gedung kos",
            type=["jpg", "jpeg", "png"]
        )
        if uploaded_file:
            image = Image.open(uploaded_file).convert("RGB")
            img = np.array(image)
            img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

            st.subheader("Gambar Original")
            st.image(img, channels="BGR")
            top_matches, vis = match_image(img, st.session_state.model, use_roi=True, top_n=3)
            st.subheader("Hasil Prediksi")
            if top_matches:
                for i, (label, score, _, _, _) in enumerate(top_matches):
                    st.write(f"**{i+1}. {label}** | Inlier Score: {score}")
            else:
                st.write("Tidak ada kecocokan yang cocok.")
            if vis is not None:
                st.image(vis, channels="BGR", caption="Top Match Keypoint Correspondences")
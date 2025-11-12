# streamlit_pytorch_ensemble_dynamic.py

import streamlit as st
import torch
import torchaudio
import torchaudio.transforms as T
import torch.nn.functional as F
import torch.nn as nn
import os
import numpy as np

st.set_page_config(page_title="Sound Classification Ensemble", layout="centered")

st.markdown("""
    <style>
        .main {
            background-color: #f8f9fa;
            padding: 2rem;
            border-radius: 12px;
            box-shadow: 0 4px 8px rgba(0,0,0,0.1);
        }
        .title { color: #007BFF; font-size: 36px; font-weight: bold; }
        .subtitle { color: #495057; font-size: 18px; }
        .prediction-box {
            background-color: #ffffff;
            border-left: 8px solid #007BFF;
            padding: 1rem;
            border-radius: 10px;
            margin-top: 20px;
            font-size: 20px;
        }
    </style>
""", unsafe_allow_html=True)

st.markdown('<div class="main">', unsafe_allow_html=True)
st.markdown('<div class="title">🔊 UrbanSound8K - Ensemble Classifier</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Upload a .wav file to classify using a dynamic ensemble of CNN models.</div>', unsafe_allow_html=True)

class AudioCNN(nn.Module):
    def __init__(self, num_classes=10):
        super(AudioCNN, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1))
        )
        self.fc = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.conv(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)

class_labels = ['air_conditioner', 'car_horn', 'children_playing', 'dog_bark',
                'drilling', 'engine_idling', 'gun_shot', 'jackhammer', 'siren', 'street_music']

@st.cache_resource
def load_ensemble_models(model_dir="top_models"):
    models = []
    pt_files = sorted([f for f in os.listdir(model_dir) if f.endswith(".pt")])
    for fname in pt_files:
        model_path = os.path.join(model_dir, fname)
        model = AudioCNN()
        model.load_state_dict(torch.load(model_path, map_location="cpu"))
        model.eval()
        models.append(model)
    return models

models = load_ensemble_models()

def preprocess_audio(file, target_len=88200):
    waveform, sr = torchaudio.load(file)
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    waveform = waveform / waveform.abs().max()
    if waveform.shape[1] < target_len:
        waveform = F.pad(waveform, (0, target_len - waveform.shape[1]))
    else:
        waveform = waveform[:, :target_len]
    mel = T.MelSpectrogram(sample_rate=sr, n_fft=1024, hop_length=512, n_mels=64)(waveform)
    mel_db = T.AmplitudeToDB()(mel)
    mel_db = (mel_db - mel_db.mean()) / (mel_db.std() + 1e-6)
    return mel_db.unsqueeze(0)

def predict_ensemble(file):
    x = preprocess_audio(file)
    with torch.no_grad():
        outputs = [F.softmax(model(x), dim=1) for model in models]
        avg_output = torch.stack(outputs).mean(dim=0)[0]
        top_idx = torch.argmax(avg_output).item()
        confidence = avg_output[top_idx].item()
    return class_labels[top_idx], confidence, avg_output.numpy()

uploaded_file = st.file_uploader("Upload a .wav file", type=["wav"])

if uploaded_file is not None:
    st.audio(uploaded_file, format="audio/wav")
    with st.spinner("Predicting..."):
        label, conf, probs = predict_ensemble(uploaded_file)
        st.markdown(f'<div class="prediction-box">Predicted Class: <b>{label}</b><br>Confidence: <b>{conf*100:.2f}%</b></div>', unsafe_allow_html=True)
        st.subheader("🎼 Class Probabilities")
        st.bar_chart({class_labels[i]: probs[i] for i in range(len(class_labels))})

st.markdown('</div>', unsafe_allow_html=True)

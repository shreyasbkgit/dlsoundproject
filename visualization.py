import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
import torchaudio
import torch.nn.functional as F
import matplotlib.pyplot as plt
import pandas as pd
import random

# --- Constants ---
CSV_PATH = "C:/Users/shrey/dlsound/dataset/metadata/UrbanSound8K.csv"
AUDIO_DIR = "C:/Users/shrey/dlsound/dataset/audio"
SAMPLE_RATE = 44100
N_MELS = 64
TARGET_LEN = 88200  # 4 seconds

# --- Mel transform ---
mel_transform = torchaudio.transforms.MelSpectrogram(
    sample_rate=SAMPLE_RATE,
    n_fft=1024,
    hop_length=512,
    n_mels=N_MELS
)
amplitude_to_db = torchaudio.transforms.AmplitudeToDB()

# --- Load metadata ---
df = pd.read_csv(CSV_PATH)

# --- Select 5 random samples with different classIDs ---
selected_rows = []
seen_classes = set()
while len(seen_classes) < 5:
    row = df.sample(n=1).iloc[0]
    if row['classID'] not in seen_classes:
        selected_rows.append(row)
        seen_classes.add(row['classID'])

# --- Plot ---
plt.figure(figsize=(18, 10))

for i, row in enumerate(selected_rows):
    file_path = os.path.join(
        AUDIO_DIR,
        f"fold{row['fold']}",
        row['slice_file_name']
    )
    label = row['class']
    waveform, sr = torchaudio.load(file_path)

    # Mono
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)

    # Normalize
    waveform = waveform / waveform.abs().max()

    # Pad/crop to 4s
    if waveform.shape[1] < TARGET_LEN:
        pad_len = TARGET_LEN - waveform.shape[1]
        waveform = F.pad(waveform, (0, pad_len))
    else:
        waveform = waveform[:, :TARGET_LEN]

    # Mel Spectrogram
    mel_spec = mel_transform(waveform)
    mel_spec_db = amplitude_to_db(mel_spec)
    mel_spec_db = (mel_spec_db - mel_spec_db.mean()) / (mel_spec_db.std() + 1e-6)

    # Plot
    plt.subplot(2, 3, i + 1)
    plt.imshow(mel_spec_db[0].numpy(), origin='lower', aspect='auto', cmap='magma')
    plt.title(f"Class: {label}", fontsize=14)
    plt.axis("off")

plt.suptitle("Mel-Spectrograms from 5 UrbanSound8K Classes", fontsize=18)
plt.tight_layout()
plt.show()

import librosa
import numpy as np

def extract_features(audio_path):
    audio, sample_rate = librosa.load(audio_path)

    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=sample_rate,
        n_mfcc=40
    )

    return np.mean(mfcc.T, axis=0)


print("Emotion Recognition from Speech")
print("--------------------------------")

audio_path = input("Enter audio file path: ")

try:
    features = extract_features(audio_path)
    print("\nAudio features extracted successfully!")
    print("Number of features:", len(features))

except Exception as e:
    print("Error:", e)
    
import numpy as np
from datamodels.feature_vector import FrequencyFeatureVector
from sound_features.interface import SoundFeature 
from librosa.feature import spectral_centroid, spectral_bandwidth, spectral_rolloff, chroma_cqt

class FrequencyFeature(SoundFeature):

    def compute_stats(self, audio_data, sampling_rate):
        hop_length = 512
        centroid_array = spectral_centroid(y=audio_data, sr=sampling_rate)
        centroid_mean = np.mean(centroid_array)
        centroid_std_dev = np.std(centroid_array)
        bandwidth_array = spectral_bandwidth(y=audio_data, sr=sampling_rate)
        bandwidth_mean = np.mean(bandwidth_array)
        bandwidth_std_dev = np.std(bandwidth_array)
        rolloff_array = spectral_rolloff(y=audio_data, sr=sampling_rate)
        rolloff_mean = np.mean(rolloff_array)
        chroma_matrix = chroma_cqt(y=audio_data, sr=sampling_rate, hop_length=hop_length)
        chroma_vector = np.mean(chroma_matrix, axis=1)
        # Normalize so values represent relative share (sum = 1.0)
        total = float(np.sum(chroma_vector))
        if total > 0:
            chroma_vector = chroma_vector / total
        pitch_classes = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"] 
        chroma_by_pitch_class = {
            note: round(float(val), 4)
            for note, val in zip(pitch_classes, chroma_vector)
        } 
        dominant_pitch_classes = [
            note for note, _ in sorted(
                chroma_by_pitch_class.items(),
                key=lambda item: item[1],
                reverse=True
            )[:3]
        ]
        freq_vector = FrequencyFeatureVector(
            spectral_centroid_mean=centroid_mean,
            spectral_centroid_std_dev=centroid_std_dev,
            spectral_bandwidth_mean=bandwidth_mean,
            spectral_bandwidth_std_dev=bandwidth_std_dev,
            spectral_rolloff_mean=rolloff_mean,
            chroma_by_pitch_class=chroma_by_pitch_class,
            dominant_pitch_classes=dominant_pitch_classes
        )
        return freq_vector

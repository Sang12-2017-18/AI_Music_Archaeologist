import numpy as np
from librosa.feature import tempo 
from librosa.onset import onset_strength, onset_detect
from librosa import get_duration
from datamodels.feature_vector import RhythmTempoFeatureVector
from sound_features.interface import SoundFeature

class RhythmTempoFeature(SoundFeature):

    def compute_stats(self, audio_data, sampling_rate):
        duration_sec = get_duration(y=audio_data, sr=sampling_rate)
        tempo_res = tempo(y=audio_data, sr=sampling_rate)
        tempo_bpm = round(float(np.atleast_1d(tempo_res)[0]), 4)
        onset_env = onset_strength(y=audio_data, sr=sampling_rate)
        onset_strength_mean = round(float(np.mean(onset_env)), 4)
        onset_strength_std_dev = round(float(np.std(onset_env)), 4)
        onset_frames = onset_detect(y=audio_data, sr=sampling_rate, onset_envelope=onset_env)
        onset_density_per_sec = round(float(len(onset_frames) / duration_sec), 4) if duration_sec > 0 else 0.0000
        return RhythmTempoFeatureVector(
            tempo_bpm=tempo_bpm,
            onset_strength_mean=onset_strength_mean,
            onset_strength_std_dev=onset_strength_std_dev,
            onset_density_per_sec=onset_density_per_sec
        )        
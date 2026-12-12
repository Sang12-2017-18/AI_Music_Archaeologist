import numpy
from sound_features.interface import SoundFeature
from datamodels.feature_vector import AmplitudeFeatureVector
from librosa.feature import rms 

class AmplitudeFeature(SoundFeature):

    def compute_stats(self, audio_data, sampling_rate):
        rms_energy_vals = rms(y=audio_data)
        mean_rms = round(float(numpy.mean(rms_energy_vals, axis=1)[0]), 4)
        std_dev_rms = round(float(numpy.std(rms_energy_vals, axis=1)[0]), 4)
        range_rms = round(float(numpy.ptp(rms_energy_vals, axis=1)[0]), 4)  # Dynamic range: difference between max and min RMS 
        amp_vector = AmplitudeFeatureVector(mean_rms=mean_rms, std_dev_rms=std_dev_rms, range_rms=range_rms)
        return amp_vector


import numpy as np
from librosa.feature import mfcc
from datamodels.feature_vector import TimbreFeatureVector
from sound_features.interface import SoundFeature 

class TimbreFeature(SoundFeature):

    def compute_stats(self, audio_data, sampling_rate): 
        mfcc_matrix = mfcc(y=audio_data, sr=sampling_rate, n_mfcc=20)
        # Transpose to get shape (time_steps, n_mfcc) for row-wise aggregation
        mfcc_transposed = mfcc_matrix.T
        # Calculate mean and std for each of the 13 coefficients
        mean_mfcc = np.mean(mfcc_transposed, axis=0)
        std_mfcc = np.std(mfcc_transposed, axis=0)
        mfcc_dict = {}
        counter = 0
        for i_mean, i_std in zip(mean_mfcc, std_mfcc, strict=True):
            mfcc_dict[f'mfcc_{counter}'] = {
                "mean": round(float(i_mean), 4),
                "std_dev": round(float(i_std), 4)
            } 
            counter += 1 
        return TimbreFeatureVector(
            mfcc_coefficients=mfcc_dict
        )

from pydantic import BaseModel, Field

class AmplitudeFeatureVector(BaseModel):
    mean_rms: float = Field(..., description="Mean value of RMS energy of audio")
    std_dev_rms: float = Field(..., description="Standard deviation of RMS energy of audio")
    range_rms: float = Field(..., description="Range of RMS energy of audio")

class FrequencyFeatureVector(BaseModel):
    spectral_centroid_mean: float = Field(..., description="Overall center of mass of frequency spectrum")
    spectral_centroid_std_dev: float = Field(..., description="How much the acoustic brightness of sound shifts over time")
    spectral_bandwidth_mean: float = Field(..., description="Describes how spread out are the frequencies around the centroid, indicates density")
    spectral_bandwidth_std_dev: float = Field(..., description="Describes how spread out are the frequencies around the centroid, indicates spread of spectrum")
    spectral_rolloff_mean: float = Field(..., description="Defines upper bound of audio energy")
    chroma_by_pitch_class: dict = Field(..., description="Measures distribution of energy across the 12 universal musical pitch classes (C through B), ignoring octaves to reveal active note classes")
    dominant_pitch_classes: list[str] = Field(..., description="Lists the top three dominant pitch classes")

class TimbreFeatureVector(BaseModel):
    mfcc_coefficients: dict[str, dict] = Field(..., description="MFCCs capture the overall sound texture or \"color\" (timbre) of audio—the quality that lets you tell instruments or voices apart")

class RhythmTempoFeatureVector(BaseModel):
    tempo_bpm: float = Field(..., description="The overall pace of the track, in beats per minute (bpm)")
    onset_strength_mean: float = Field(..., description="Measures how sharply new musical events or \"attacks\" (like piano key strikes or rhythmic accents) stand out over time. The mean shows typical attack intensity")
    onset_strength_std_dev: float = Field(..., description="The standard deviation shows how much the attack fluctuates")   
    onset_density_per_sec: float = Field(..., description="Counts detected note/event onsets divided by track duration.")

class FeatureVector(BaseModel):
    amplitude_vector: AmplitudeFeatureVector
    frequency_vector: FrequencyFeatureVector
    timbre_vector: TimbreFeatureVector
    rhythm_vector: RhythmTempoFeatureVector
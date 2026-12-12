from abc import ABC, abstractmethod

class SoundFeature(ABC):

    @abstractmethod
    def compute_stats(self, *args, **kwargs):
        pass 

# utils/threshold.py
class ThresholdChecker:
    """Serializable class for threshold checking"""
    def __init__(self, threshold):
        self.threshold = threshold
        
    def __call__(self, x):
        return x >= self.threshold
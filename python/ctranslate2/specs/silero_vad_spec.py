from ctranslate2.specs import common_spec, model_spec


class LSTMSpec(model_spec.LayerSpec):
    def __init__(self):
        self.weight_ih = None
        self.weight_hh = None
        self.bias_ih = None
        self.bias_hh = None


class SileroVADSpec(model_spec.ModelSpec):
    """Silero VAD v6: STFT conv, 4 conv blocks, LSTM, 1x1 conv decoder."""

    def __init__(self):
        super().__init__()
        self.stft = common_spec.Conv1DSpec()
        self.encoder_0 = common_spec.Conv1DSpec()
        self.encoder_1 = common_spec.Conv1DSpec()
        self.encoder_2 = common_spec.Conv1DSpec()
        self.encoder_3 = common_spec.Conv1DSpec()
        self.lstm = LSTMSpec()
        self.decoder = common_spec.Conv1DSpec()

    @property
    def name(self):
        return "SileroVADSpec"

    @property
    def revision(self):
        return 1

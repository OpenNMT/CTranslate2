import argparse

import numpy as np

from ctranslate2.converters.converter import Converter
from ctranslate2.specs.silero_vad_spec import SileroVADSpec


class SileroVADConverter(Converter):
    """Converts faster-whisper's silero_vad_v6.onnx file (requires the onnx package)."""

    def __init__(self, onnx_path: str):
        self._onnx_path = onnx_path

    def convert(self, output_dir, vmap=None, quantization=None, force=False):
        """Converts the model using float32 weights only."""
        if quantization not in (None, "float32"):
            raise ValueError("Silero VAD only supports float32 weights")
        return super().convert(output_dir, vmap, quantization, force)

    def _load(self):
        import onnx

        from onnx import numpy_helper

        weights = {
            i.name: numpy_helper.to_array(i)
            for i in onnx.load(self._onnx_path).graph.initializer
        }

        try:
            return self._build_spec(weights)
        except KeyError as error:
            raise ValueError(
                "Unsupported Silero VAD ONNX export (missing initializer %r). "
                "Use silero_vad_v6.onnx from faster-whisper." % error.args[0]
            ) from None

    @staticmethod
    def _build_spec(weights):
        spec = SileroVADSpec()
        spec.stft.weight = weights["encoder.feature_extractor.forward_basis_buffer"]
        for i in range(4):
            layer = getattr(spec, "encoder_%d" % i)
            layer.weight = weights["encoder.conv_layers.%d.weight" % i]
            layer.bias = weights["encoder.conv_layers.%d.bias" % i]
        spec.decoder.weight = weights["decoder.conv1d.weight"]
        spec.decoder.bias = weights["decoder.conv1d.bias"]

        # ONNX LSTM: gate blocks are (i, o, f, c) and B = [Wb (4H), Rb (4H)].
        # CTranslate2 LSTMCell: gate blocks are (i, f, g=c, o), like torch.nn.LSTMCell.
        def reorder(a):
            i, o, f, c = np.split(a, 4)
            return np.concatenate([i, f, c, o])

        bias = weights["onnx::LSTM_211"][0]
        spec.lstm.weight_ih = reorder(weights["onnx::LSTM_209"][0])
        spec.lstm.weight_hh = reorder(weights["onnx::LSTM_210"][0])
        spec.lstm.bias_ih = reorder(bias[:512])
        spec.lstm.bias_hh = reorder(bias[512:])
        return spec


def main():
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        "--model", required=True, help="Path to faster-whisper's silero_vad_v6.onnx."
    )
    Converter.declare_arguments(parser, quantization_choices=["float32"])
    args = parser.parse_args()
    SileroVADConverter(args.model).convert_from_args(args)


if __name__ == "__main__":
    main()

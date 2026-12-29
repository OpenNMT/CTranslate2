import argparse

from ctranslate2.converters.converter import Converter
from ctranslate2.specs.silero_vad_spec import SileroVADSpec

_KINDS = ("weight", "bias")
_LSTM_KINDS = ("weight_ih", "weight_hh", "bias_ih", "bias_hh")

# Spec variable -> tensor name in each supported file. Both files use torch's layout,
# including the LSTM gate order (i, f, g, o), which is also CTranslate2's.
SAFETENSORS_NAMES = {
    "stft/weight": "stft_conv.weight",
    **{"decoder/%s" % k: "final_conv.%s" % k for k in _KINDS},
    **{
        "encoder_%d/%s" % (i, k): "conv%d.%s" % (i + 1, k)
        for i in range(4)
        for k in _KINDS
    },
    **{"lstm/%s" % k: "lstm_cell.%s" % k for k in _LSTM_KINDS},
}
ONNX_NAMES = {
    "stft/weight": "model.stft.forward_basis_buffer",
    **{"decoder/%s" % k: "model.decoder.decoder.2.%s" % k for k in _KINDS},
    **{
        "encoder_%d/%s" % (i, k): "model.encoder.%d.reparam_conv.%s" % (i, k)
        for i in range(4)
        for k in _KINDS
    },
    **{"lstm/%s" % k: "model.decoder.rnn.%s" % k for k in _LSTM_KINDS},
}


class SileroVADConverter(Converter):
    """Converts the 16 kHz model from snakers4/silero-vad.

    Accepts silero_vad_16k.safetensors (requires the safetensors package) or
    silero_vad_16k_op15.onnx (requires the onnx package).
    """

    def __init__(self, model_path: str):
        self._model_path = model_path

    def convert(self, output_dir, vmap=None, quantization=None, force=False):
        """Converts the model using float32 weights only."""
        if quantization not in (None, "float32"):
            raise ValueError("Silero VAD only supports float32 weights")
        return super().convert(output_dir, vmap, quantization, force)

    def _load(self):
        if self._model_path.endswith(".onnx"):
            import onnx

            from onnx import numpy_helper

            weights = {
                i.name: numpy_helper.to_array(i)
                for i in onnx.load(self._model_path).graph.initializer
            }
            names = ONNX_NAMES
        else:
            from safetensors.numpy import load_file

            weights = load_file(self._model_path)
            names = SAFETENSORS_NAMES

        try:
            return self._build_spec(weights, names)
        except KeyError as error:
            raise ValueError(
                "Unsupported Silero VAD file (missing tensor %r). Use "
                "silero_vad_16k.safetensors or silero_vad_16k_op15.onnx from "
                "snakers4/silero-vad." % error.args[0]
            ) from None

    @staticmethod
    def _build_spec(weights, names):
        spec = SileroVADSpec()
        for variable, name in names.items():
            layer, attribute = variable.split("/")
            setattr(getattr(spec, layer), attribute, weights[name])
        return spec


def main():
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        "--model",
        required=True,
        help="Path to silero_vad_16k.safetensors or silero_vad_16k_op15.onnx.",
    )
    Converter.declare_arguments(parser, quantization_choices=["float32"])
    args = parser.parse_args()
    SileroVADConverter(args.model).convert_from_args(args)


if __name__ == "__main__":
    main()

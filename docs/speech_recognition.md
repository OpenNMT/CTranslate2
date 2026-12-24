# Speech recognition

CTranslate2 integrates experimental speech-to-text models:

* [`ctranslate2.models.Whisper`](python/ctranslate2.models.Whisper.rst)
* [`ctranslate2.models.Wav2Vec2`](python/ctranslate2.models.Wav2Vec2.rst)
* [`ctranslate2.models.Wav2Vec2Bert`](python/ctranslate2.models.Wav2Vec2Bert.rst)

For voice activity detection, which can be used to skip silence and noise before
speech recognition, see the [Silero VAD guide](guides/silero_vad.md).

```{tip}
See the {ref}`guides/transformers:whisper` and {ref}`guides/transformers:wav2vec2` examples in the Transformers guide.
```

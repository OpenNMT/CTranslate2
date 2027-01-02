#! /bin/bash

set -e
set -x

# force use pip < 24.1
python -m pip install 'pip<24.1'

# Install test rquirements
pip cache purge
pip --no-cache-dir install -r python/tests/requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
pip uninstall -y ctranslate2

# Optionally override the Transformers version (e.g. to also test the latest 4.x release).
if [ -n "$TRANSFORMERS_VERSION" ]; then
    pip --no-cache-dir install "transformers==$TRANSFORMERS_VERSION"
fi

# Download test data
curl -fo transliteration-aren-all.tar.gz https://opennmt-models.s3.amazonaws.com/transliteration-aren-all.tar.gz
tar xf transliteration-aren-all.tar.gz -C tests/data/models/
rm transliteration-aren-all.tar.gz

curl -fO https://object.pouta.csc.fi/OPUS-MT-models/en-de/opus-2020-02-26.zip
python -m zipfile -e opus-2020-02-26.zip tests/data/models/opus-mt-ende
rm opus-2020-02-26.zip

# Aspect-Oriented Sentiment Analysis in Bengali
Independent comparative implementation using the BABSA research dataset: https://github.com/MFRSiam/BanglaABSA . Cite the dataset authors and check their data usage terms. The repository describes Bengali text with aspect and sentiment annotations, so translation and BART weak labelling are not required. Actual dataset files could not be retrieved in the build environment; no dataset or fabricated metrics are bundled.

## Mac setup
```
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
brew install libomp  # if XGBoost reports missing libomp
 git clone https://github.com/MFRSiam/BanglaABSA.git source_data
find source_data/data -type f
```
Follow the source dataset links if the repository only contains metadata. Inspect the actual CSV/JSON/JSONL:
```
python prepare.py PATH_TO_DATA --inspect
python prepare.py PATH_TO_DATA --text ACTUAL_TEXT_COLUMN --aspect ACTUAL_ASPECT_COLUMN --sentiment ACTUAL_LABEL_COLUMN
```
For a list of aspect dictionaries per review use `--nested --aspect-key ACTUAL_ASPECT_KEY --label-key ACTUAL_LABEL_KEY`. Other formats need an adapter; numeric labels must be mapped using source documentation. The exact source schema is unverified. If official train/test splits exist, preserve them instead of using the generated 70/15/15 grouped split; do not combine official held-out data into training. The supplied split groups whitespace-normalized review text to prevent same-review leakage; near duplicates are not removed. Conflicting labels are excluded and reported.

```
python train.py --model classical
python train.py --model bert --batch 2
python train.py --model roberta --batch 2
python train.py --model muril --batch 2
python train.py --model mbert --batch 2
python -m streamlit run app.py
```
Alternatively `python train.py --model all` runs all eight required models. Optional `--model banglabert` or `--model xlmr`. Use Colab GPU for full transformer training if Mac memory is insufficient. Hugging Face downloads require internet. English BERT/RoBERTa are comparison baselines, not expected to tokenize Bengali well. BanglaBERT may benefit from its recommended normalization (not included). The task is aspect-conditioned sentiment classification, not automatic aspect extraction; user supplies aspect. Metrics and confusion matrices are generated only after real training. Timing includes saving for training and evaluation overhead for transformers; not a strict latency benchmark. No claim of best model until results exist. This code is not the original repository's benchmark implementation.

# Datasets (not redistributed)

Download the official test (and train, where only the label vocabulary is read) splits and place them as below. `JEV_DATA_ROOT` points at this folder.

| folder | source |
|---|---|
| `Hinglish-TOP-Dataset/` | https://github.com/google-research-datasets/Hinglish-TOP-Dataset (keep its `Dataset/Human Annotated Data/{train,test}.tsv`) |
| `banking77/` | https://github.com/PolyAI-LDN/task-specific-datasets (`train.csv`, `test.csv`) |
| `tweeteval_sentiment/`, `tweeteval_irony/` | https://huggingface.co/datasets/cardiffnlp/tweet_eval |
| `emotion/` | https://huggingface.co/datasets/dair-ai/emotion |
| `snli/` | https://huggingface.co/datasets/stanfordnlp/snli |
| `sst5/` | https://huggingface.co/datasets/SetFit/sst5 |

Expected test sizes: Hinglish-TOP 6,513; BANKING77 3,080; TweetEval sentiment 12,284; Emotion 2,000; TweetEval irony 784; SNLI 10,000 (176 unlabeled rows excluded -> 9,824); SST-5 2,210. Total evaluated: 36,695.

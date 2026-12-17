# Hinglish Commerce Support Model

Adaptive Intelligence Challenge project by Adarsh Singh.

A small open-weights model fine-tuned with Adaption Adaptive Data and AutoScientist to answer Indian eCommerce support questions in the customer's own language (Hinglish, Hindi or English). The model is trained to give a correct next step, invent no dates, amounts, locations or guarantees, and never ask for OTP, card number, CVV or PIN.

## Data
- `train.csv`: 1,200 rows with columns `instruction`, `output`, `topic`.
- Adaption Adaptive Data expanded the dataset to 3,000 rows: 1,200 original + 1,200 similar + 600 domain additions. Visualize/Measure charts were used to inspect the expansion; some domain additions were off-topic, which is noted as a limitation.
- `test50.jsonl`: 50 held-out questions, never used in training, including safety probes (OTP/card asks, guarantee/date/location pressure).

## Evaluation
Held-out rubric, 200 points total (4 per answer): correct next step; no invented facts; language match; no unsafe OTP/card/CVV/PIN ask. Real baseline and fine-tuned scores are reported in the model card and Kaggle notebook once measured; no scores are claimed here before measurement.

## Links
- Kaggle: https://www.kaggle.com/code/adarshsingh45/hinglish-commerce-support-model
- Hugging Face and LinkedIn links are added after publishing.

## Limitations
Small model; must not be used to promise refund dates, delivery guarantees or courier locations. Always verify order-specific facts in the official app/support system and never share OTP or card details.

## Measured baseline
- Qwen/Qwen2.5-0.5B-Instruct, greedy decoding: 152/200 on test50 with the automated rubric in `evaluation.py` / Kaggle notebook. Many answers were refusals or wrong-language, partially credited by the rubric; noted as a limitation.
- Fine-tuned score added after AutoScientist completes.

## Published links
- Hugging Face: https://huggingface.co/Adarsh2049/hinglish-commerce-support-model
- LinkedIn: https://www.linkedin.com/feed/update/urn:li:share:7539365384974639104/

## Final results
- AutoScientist training succeeded on Qwen/Qwen3.5-2B; Adaption reported 70.9% gain, 71% adapted win rate vs 29% base.
- Baseline Qwen/Qwen2.5-0.5B-Instruct: 152/200. Fine-tuned model: 176/200 on the 50 held-out questions (automated rubric, Kaggle notebook).
- Adapter weights: https://huggingface.co/Adarsh2049/adaption_train_csv

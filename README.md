# Spam Detection Agent

An explainable SMS and email spam and phishing classifier built with FastAPI and a pure-Python Multinomial Naive Bayes model (unigrams + bigrams with Laplace smoothing) paired with deterministic phishing heuristics.

## What it does
- Scores any pasted SMS, WhatsApp, or email message from 0% to 100% spam risk (`Safe`, `Suspicious`, or `Spam`).
- Explains every verdict by listing triggered phishing signals (credential/OTP requests, urgency pressure, financial bait, shortened URLs, excessive caps) alongside the highest-weighted Naive Bayes tokens.
- Supports batch scanning for multiple messages at once (one per line).
- Runs 100% locally with zero external API keys or heavy ML dependencies.

## Run locally
```bash
pip install -r requirements.txt
uvicorn app:app --reload
```
Open `http://127.0.0.1:8000` in your browser.

## Author
Popoola William Ariseoluwa (Financial Technology, `24AG034864`)

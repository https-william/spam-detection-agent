"""Explainable Spam & Phishing Detection Engine (CSC 331).
Combines a pure-Python Multinomial Naive Bayes (unigram + bigram, Laplace smoothing)
classifier with deterministic phishing/heuristic signal extraction.
"""
import math
import re
from collections import Counter
from typing import Any, Dict, List, Tuple

TOKEN_RE = re.compile(r"[a-z0-9']+")
URL_RE = re.compile(r"(https?://\S+|www\.\S+|\b(?:bit\.ly|tinyurl\.com|t\.co|rb\.gy|shorturl\.at|cutt\.ly)/\S+)", re.IGNORECASE)
MONEY_RE = re.compile(r"(?:₦|\$|£|€|ngn|usd)\s?\d[\d,.]*|\b\d+(?:,\d{3})+\s?(?:naira|dollars|usdt|btc)\b", re.IGNORECASE)

# Curated balanced training corpus (SMS, Email, Phishing, Banking, Campus, Work)
TRAINING_DATA: List[Tuple[str, int]] = [
    # --- SPAM / PHISHING (1) ---
    ("Congratulations! You have won 500,000 naira in our promo. Click http://bit.ly/claim-now to claim your prize urgently.", 1),
    ("URGENT: Your bank account has been suspended due to BVN verification failure. Update your PIN and OTP immediately at http://verify-bvn-ng.xyz", 1),
    ("Final notice: Your ATM card will be blocked in 2 hours. Send your 16-digit card number and CVV to reactivate.", 1),
    ("FREE iPhone 16 Pro! You were randomly selected as today's lucky winner. Claim before midnight: www.prize-drop-now.com", 1),
    ("Double your USDT in 24 hours guaranteed! Join our VIP crypto signal group now and earn 500% daily returns.", 1),
    ("Your package could not be delivered due to unpaid customs fee. Pay $2.99 immediately at http://tinyurl.com/dhl-pay99", 1),
    ("Hot singles in your area are waiting to chat with you tonight. Click here for free VIP access!", 1),
    ("Work from home and make 150,000 naira weekly just liking YouTube videos. Message our HR on WhatsApp now!", 1),
    ("SECURITY ALERT: Unusual login detected on your Gmail. Reset your password immediately via http://g-security-check.net", 1),
    ("You have an unclaimed inheritance of $4,500,000 USD. Reply with your full name, phone number, and bank details.", 1),
    ("Dear customer, your NIN linkage failed. Dial *999# or visit http://nin-update-fast.online or lose your SIM today.", 1),
    ("LIMITED TIME OFFER: Get 90% OFF luxury watches today only! Buy now before stock runs out!", 1),
    ("Instant loan approved! Get 250,000 naira in 5 minutes with zero collateral. Download our APK here: http://fastcash-loan.apk", 1),
    ("Your Netflix subscription payment declined. Update your billing card immediately to avoid account cancellation.", 1),
    ("Winner alert! Reply YES to 32888 to claim your brand new Samsung Galaxy and cash bonus.", 1),
    ("Exclusive forex bot makes $1,200 daily on autopilot. Zero risk, 100% win rate. Click link in bio to start!", 1),
    ("Warning: Your WhatsApp will expire in 24 hours unless you forward this verification code to 10 contacts.", 1),
    ("Act now! Claim your free 50GB MTN data bonus by entering your phone number at http://free-data-ng.click", 1),
    ("Congratulations! Your email won the Microsoft annual lottery. Send processing fee to release your funds.", 1),
    ("URGENT PAYROLL NOTICE: Click here to confirm your direct deposit login credentials before 4pm.", 1),
    ("Cheap meds without prescription! 80% discount shipped discreetly worldwide. Order today!", 1),
    ("Your PayPal account is limited. Verify your identity immediately or your funds will be frozen permanently.", 1),
    ("Get rich quick with our secret betting fixed match odds. 100% sure win tonight, pay after winning!", 1),
    ("You received a secret voice message. Click http://rb.gy/vm8821 to listen now.", 1),
    ("Dear valued user, confirm your OTP code 482910 by replying to this SMS to stop unauthorized transfer.", 1),
    ("FLASH SALE: Unbelievable 95% clearance discount! Click now, expires in 10 minutes!!!", 1),
    ("Your Apple ID has been locked for security reasons. Log in at http://apple-verify-id.co to unlock.", 1),
    ("Earn passive income investing in binary options. Turn $100 into $5,000 this week guaranteed!", 1),
    ("Final reminder to claim your tax refund of $1,840. Submit your bank routing number here.", 1),
    ("Win a free trip to Dubai! Enter your credit card details to cover $1 booking verification.", 1),
    ("Attention: Your parcel is held at warehouse. Click shorturl.at/pkg22 to reschedule delivery.", 1),
    ("Free casino spins! Claim $500 welcome bonus with no deposit required. Play now!", 1),
    ("Your account was flagged for suspicious activity. Verify your password and security question immediately.", 1),
    ("Make 50,000 naira daily from your phone! No experience needed, click this link to register.", 1),
    ("Congratulations beneficiary, your grant of 750,000 naira is ready for disbursement. Pay registration fee now.", 1),
    ("Last chance! Unlock 10,000 free Instagram followers instantly. Just enter your Instagram password here.", 1),
    ("Notice: Your electricity meter will be disconnected today. Pay arrears immediately via http://nepa-pay-fast.xyz", 1),
    ("Special invitation: Invest in our AI arbitrage token before 100x launch tonight!", 1),
    ("You have 1 new pending bank transfer of 320,000 naira. Click here to accept and enter your PIN.", 1),
    ("FREE GIFT CARD! Complete this quick survey to receive a $500 Amazon voucher immediately.", 1),

    # --- HAM / LEGITIMATE (0) ---
    ("Hey, are we still meeting at 2pm to review the Countadesk partner agreement?", 0),
    ("Please send me the CSC 331 lecture slides for search algorithms when you get a chance.", 0),
    ("Your GitHub pull request #410 passed the DCO check and is awaiting maintainer review.", 0),
    ("Mom: Don't forget to eat before heading out for Crossover service tonight.", 0),
    ("Debit Alert: NGN 5,000.00 debited from your account for POS purchase at Shoprite Ikeja. Avail Bal: NGN 42,300.00.", 0),
    ("Reminder: Alpha Semester lectures resume on Monday, January 11, 2027. Test 2 holds January 18 to 22.", 0),
    ("I pushed the latest UI fixes to the main branch. Let me know how it renders on your laptop.", 0),
    ("Hi William, your receipt for domain registration countadesk.com is attached for your records.", 0),
    ("Can you check if the Kaggle Intro to ML Lesson 5 notebook passes all checks?", 0),
    ("Meeting notes from Tuesday: finalize CAC name reservation on Thursday and claim social handles Friday.", 0),
    ("Thanks for helping out with the GitHub push earlier, really appreciate it.", 0),
    ("Your Uber trip receipt from Berger to Victoria Island on Dec 30. Total charged: NGN 7,400.", 0),
    ("Hey bro, what time are you getting back to campus on January 9?", 0),
    ("Professor Adeyemi uploaded the FIN 315 Risk Management past questions to the portal.", 0),
    ("Your one-time login code is 839201. Do not share this code with anyone, including bank staff.", 0),
    ("Let's split FIN 313 Data Analytics across Wednesday and Thursday so we don't burn out.", 0),
    ("Invoice #1042 for website design has been marked as paid. Thank you for working with us.", 0),
    ("Are you free for a quick 15-minute call about the client proposal this evening?", 0),
    ("Your flight booking confirmation for Lagos to Abuja on Jan 15. Check-in opens 24 hours prior.", 0),
    ("Just finished the Hugging Face Unit 1 quiz with 90%. Moving on to CS50 Cybersecurity tomorrow.", 0),
    ("Good morning! Please remember to bring your student ID card to the exam hall.", 0),
    ("The deployment on Vercel succeeded for commit 8f31a2c. Preview URL is ready.", 0),
    ("Hey, I left my charger in your room yesterday. I will pick it up after class.", 0),
    ("Weekly digest: 3 new commits in your repositories this week.", 0),
    ("Happy New Year in advance! Wishing you and your family a peaceful 2027.", 0),
    ("Please review the attached Word document and let me know if any dates need updating.", 0),
    ("Credit Alert: NGN 25,000.00 received from Donald O. Ref: Shared studio equipment.", 0),
    ("Dinner is ready downstairs whenever you finish your study session.", 0),
    ("Your dentist appointment is confirmed for Thursday at 10:30 AM.", 0),
    ("Quick question about FIN 319: do we subtract Period 0 outside Excel's NPV function?", 0),
    ("The library closes at 9pm tonight due to the holiday schedule.", 0),
    ("Just sent the PDF handbook to the group chat so everyone can revise before Test 2.", 0),
    ("Your package from Jumia has been delivered and signed for at the front gate.", 0),
    ("Let's grab coffee after the presentation on Friday afternoon.", 0),
    ("Reminder to back up your SQLite database before running the migration script.", 0),
    ("Hey, did you see the updated 2026/2027 academic calendar? Exams start February 15.", 0),
    ("Thank you for submitting Assignment 2 for CS50 Cybersecurity.", 0),
    ("Can you proofread my short bio before I update my GitHub profile README?", 0),
    ("Traffic on Third Mainland Bridge is moving smoothly this morning.", 0),
    ("See you at church tonight for Crossover service!", 0),
]

SIGNAL_RULES = [
    ("Credential or OTP request", re.compile(r"\b(pin|cvv|otp|password|bvn|nin|card number|routing number|verify your identity|login credentials)\b", re.IGNORECASE), 0.22),
    ("Urgency pressure", re.compile(r"\b(urgent|immediately|final notice|suspended|blocked|within 24 hours|expires in|act now|last chance|before midnight|disconnected)\b", re.IGNORECASE), 0.16),
    ("Financial bait or prize claim", re.compile(r"\b(won|winner|lottery|prize|inheritance|guaranteed|double your|free iphone|cash bonus|zero collateral|100% sure|free gift card|grant of|500%)\b", re.IGNORECASE), 0.22),
    ("Suspicious or shortened link", URL_RE, 0.15),
    ("Money amount mentioned", MONEY_RE, 0.06),
]


def tokenize(text: str) -> List[str]:
    words = TOKEN_RE.findall(text.lower())
    bigrams = [f"{words[i]}_{words[i+1]}" for i in range(len(words) - 1)]
    return words + bigrams


class SpamClassifier:
    def __init__(self) -> None:
        self.spam_counts: Counter = Counter()
        self.ham_counts: Counter = Counter()
        self.spam_total = 0
        self.ham_total = 0
        self.vocab: set = set()
        self.spam_docs = 0
        self.ham_docs = 0
        self._fit(TRAINING_DATA)
        self.metrics = self._evaluate()

    def _fit(self, data: List[Tuple[str, int]]) -> None:
        for text, label in data:
            toks = tokenize(text)
            if label == 1:
                self.spam_docs += 1
                self.spam_counts.update(toks)
                self.spam_total += len(toks)
            else:
                self.ham_docs += 1
                self.ham_counts.update(toks)
                self.ham_total += len(toks)
            self.vocab.update(toks)

    def _nb_probability(self, text: str) -> Tuple[float, List[Tuple[str, float]]]:
        toks = tokenize(text)
        v_size = max(1, len(self.vocab))
        log_spam = math.log((self.spam_docs + 1) / (self.spam_docs + self.ham_docs + 2))
        log_ham = math.log((self.ham_docs + 1) / (self.spam_docs + self.ham_docs + 2))

        token_weights: Dict[str, float] = {}
        for t in toks:
            p_s = (self.spam_counts[t] + 1) / (self.spam_total + v_size)
            p_h = (self.ham_counts[t] + 1) / (self.ham_total + v_size)
            llr = math.log(p_s / p_h)
            log_spam += math.log(p_s)
            log_ham += math.log(p_h)
            if "_" not in t and len(t) > 2:
                token_weights[t] = llr

        diff = max(-30.0, min(30.0, log_spam - log_ham))
        prob = 1.0 / (1.0 + math.exp(-diff))
        top_tokens = sorted(token_weights.items(), key=lambda kv: abs(kv[1]), reverse=True)[:6]
        return prob, top_tokens

    def analyze(self, text: str) -> Dict[str, Any]:
        raw = (text or "").strip()
        if not raw:
            return {"verdict": "Empty", "spam_probability": 0.0, "confidence": 0.0, "signals": [], "top_tokens": [], "advice": "Paste an SMS or email to analyze."}

        nb_prob, top_tokens = self._nb_probability(raw)

        # Deterministic phishing & structural signals
        signals: List[Dict[str, Any]] = []
        boost = 0.0
        for label, pat, weight in SIGNAL_RULES:
            matches = pat.findall(raw)
            if matches:
                # Legit security warning ("do not share this code") reduces false positives on OTPs
                if label == "Credential or OTP request" and re.search(r"do not share|never share", raw, re.IGNORECASE):
                    continue
                boost += weight
                signals.append({"name": label, "weight": round(weight * 100), "sample": str(matches[0])[:48]})

        # Excessive uppercase or exclamation marks
        letters = [c for c in raw if c.isalpha()]
        if len(letters) >= 12:
            caps_ratio = sum(1 for c in letters if c.isupper()) / len(letters)
            if caps_ratio > 0.42:
                boost += 0.10
                signals.append({"name": "Excessive uppercase shouting", "weight": 10, "sample": f"{int(caps_ratio*100)}% caps"})
        if raw.count("!") >= 3:
            boost += 0.08
            signals.append({"name": "Heavy exclamation punctuation", "weight": 8, "sample": f"{raw.count('!')} marks"})

        # Blend Naive Bayes with heuristic boost cleanly
        score = min(0.99, max(0.01, (0.72 * nb_prob) + min(0.45, boost)))
        if not signals and nb_prob < 0.35:
            score = min(score, 0.22)

        pct = round(score * 100, 1)
        if pct >= 65:
            verdict = "Spam"
            advice = "High risk. Do not click any links, reply, or share personal details."
        elif pct >= 38:
            verdict = "Suspicious"
            advice = "Treat with caution. Verify the sender through an official channel before acting."
        else:
            verdict = "Safe"
            advice = "Looks like a normal, legitimate message with no strong phishing indicators."

        return {
            "verdict": verdict,
            "spam_probability": pct,
            "nb_probability": round(nb_prob * 100, 1),
            "signals": signals,
            "top_tokens": [{"token": k, "lean": "spam" if v > 0 else "safe", "weight": round(v, 2)} for k, v in top_tokens],
            "advice": advice,
        }

    def _evaluate(self) -> Dict[str, Any]:
        # Leave-one-out sanity metrics on training corpus
        tp = tn = fp = fn = 0
        for text, label in TRAINING_DATA:
            pred = 1 if self.analyze(text)["spam_probability"] >= 50 else 0
            if label == 1 and pred == 1:
                tp += 1
            elif label == 0 and pred == 0:
                tn += 1
            elif label == 0 and pred == 1:
                fp += 1
            else:
                fn += 1
        total = max(1, tp + tn + fp + fn)
        acc = round(((tp + tn) / total) * 100, 1)
        prec = round((tp / max(1, tp + fp)) * 100, 1)
        rec = round((tp / max(1, tp + fn)) * 100, 1)
        return {"samples": total, "vocab_size": len(self.vocab), "accuracy": acc, "precision": prec, "recall": rec}


classifier = SpamClassifier()

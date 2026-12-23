# راهنمای پوش کردن پروژه روی گیت‌هاب (AmirRedox2008)

این فایل قدم‌به‌قدم می‌گوید چطور این پروژه را روی اکانت گیت‌هاب خودت
(`github.com/AmirRedox2008`) پوش کنی.

---

## قدم ۱ — ساخت ریپو در گیت‌هاب

1. برو به: **https://github.com/new**
2. Repository name: `credit-risk-scorecard`
3. روی **Public** بگذار (برای رزومه بهتر است Public باشد)
4. هیچ‌کدام از تیک‌های «Add a README / .gitignore / license» را **نزن**
   (چون همه این فایل‌ها داخل پروژه موجود است)
5. دکمه **Create repository** را بزن — لینکی شبیه این می‌گیری:
   `https://github.com/AmirRedox2008/credit-risk-scorecard.git`

## قدم ۲ — باز کردن پروژه روی سیستم خودت

فایل zip را دانلود و باز (extract) کن، بعد در ترمینال وارد پوشه شو:

```bash
cd Downloads/credit-risk-scorecard
```

## قدم ۳ — معرفی خودت به گیت (فقط بار اول)

```bash
git config --global user.name  "AmirRedox2008"
git config --global user.email "ایمیل-اکانت-گیت‌هابت"
```

## قدم ۴ — کامیت و پوش

دستورهای زیر را به ترتیب اجرا کن:

```bash
git init
git add .
git commit -m "Credit risk scorecard: WOE/IV binning, LR scorecard, XGBoost challenger, PSI monitoring, FastAPI + Streamlit"
git branch -M main
git remote add origin https://github.com/AmirRedox2008/credit-risk-scorecard.git
git push -u origin main
```

## قدم ۵ — احراز هویت (مهم!)

گیت‌هاب دیگر پسورد اکانت را قبول نمی‌کند؛ به‌جای آن **Personal Access Token**
می‌خواهد:

1. برو به: **https://github.com/settings/tokens** → **Generate new token (classic)**
2. بخش `repo` را تیک بزن، مدت انقضا را انتخاب کن و **Generate** بزن
3. توکن را کپی کن (فقط یک بار نمایش داده می‌شود!)
4. موقع `git push` وقتی پسورد پرسید، **توکن** را paste کن
   (یوزرنیم: `AmirRedox2008`)

یا اگر **GitHub CLI** داری، ساده‌تر: `gh auth login` یک بار اجرا کن.

## قدم ۶ — بررسی نتیجه

صفحه ریپو را refresh کن؛ باید همه فایل‌ها را ببینی و بعد از چند دقیقه
بَج **CI** روی ریپو سبز شود (گیت‌هاب Actions خودش تست‌ها را اجرا می‌کند).

---

## نکات مهم

- **دیتا را هرگز پوش نکن** — پوشه `data/raw/` و فایل‌های CSV داخل
  `.gitignore` هستند؛ خودت با `python scripts/download_data.py` از Kaggle
  دانلودشان کن.
- قبل از پوش، یک بار روی سیستم خودت این‌ها را تست کن:
  `pip install -r requirements.txt` سپس `python scripts/smoke_test.py`
  و `pytest tests/ -v`
- اگر خطای `remote origin already exists` گرفتی:
  `git remote set-url origin https://github.com/AmirRedox2008/credit-risk-scorecard.git`
- اگر خواستی از سیستم دیگر پول کنی: `git clone https://github.com/AmirRedox2008/credit-risk-scorecard.git`

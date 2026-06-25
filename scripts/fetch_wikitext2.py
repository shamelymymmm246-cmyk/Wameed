#!/usr/bin/env python3
"""ينزّل ملفات WikiText-2 الحقيقية محليّاً إلى data/wikitext-2/.

يُستخدم في البيئات التي يكون فيها HuggingFace (huggingface.co) محجوباً
بسياسة الشبكة، بينما يكون GitHub متاحاً. المصدر نسخة من مستودع pytorch/examples
وهي نص WikiText الطبيعي نفسه (النسخة المرمّزة التي تحوي <unk>).

الاستخدام:
    python scripts/fetch_wikitext2.py            # إلى data/wikitext-2/
    python scripts/fetch_wikitext2.py --out DIR

ثم:
    python scripts/train_memory.py ... --data-dir data/wikitext-2
"""
import argparse
import os
import ssl
import urllib.request

BASE = ("https://raw.githubusercontent.com/pytorch/examples/main/"
        "word_language_model/data/wikitext-2")
FILES = ["train.txt", "valid.txt", "test.txt"]


def fetch(out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    # يحترم حزمة الشهادات الخاصة بالبروكسي إن وُجدت.
    ca = os.environ.get("SSL_CERT_FILE") or "/root/.ccr/ca-bundle.crt"
    ctx = ssl.create_default_context(cafile=ca) if os.path.exists(ca) else None
    for name in FILES:
        url = f"{BASE}/{name}"
        dst = os.path.join(out_dir, name)
        with urllib.request.urlopen(url, context=ctx, timeout=120) as r:
            data = r.read()
        with open(dst, "wb") as f:
            f.write(data)
        print(f"  ✓ {name}: {len(data):,} بايت -> {dst}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/wikitext-2")
    fetch(ap.parse_args().out)
    print("تمّ. مرّر --data-dir data/wikitext-2 إلى train_memory.py")

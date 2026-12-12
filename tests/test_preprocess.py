import pandas as pd
import pytest

from src.preprocess import preprocess_text, normalize_slang, remove_stopwords


def test_slang_dan_negasi_dinormalisasi():
    # catatan: pronoun (aku/kamu) adalah stopword dan dibuang saat remove_stop=True
    out = preprocess_text("gue gak seneng sama kamu")
    assert out == "tidak senang"
    assert "tidak" in out.split()      # negasi dipertahankan (KEEP_WORDS)


def test_negasi_dipertahankan_tanpa_stopword():
    out = preprocess_text("aku tidak senang", remove_stop=False, stem=False)
    assert "tidak" in out and "senang" in out


def test_input_kosong_aman():
    assert preprocess_text("") == ""
    assert preprocess_text("   ") == ""


def test_url_mention_html_dibuang():
    out = preprocess_text("liat https://x.com @user &amp; senang")
    assert "http" not in out and "@user" not in out and "&amp;" not in out


def test_deterministik():
    t = "wkwk akhirnya lulus juga, seneng banget"
    assert preprocess_text(t) == preprocess_text(t)


def test_sama_dengan_kolom_text_clean_notebook():
    df = pd.read_csv("Dataset/processed/EmoTweetID-Human-preprocessed.csv")
    for _, r in df.head(5).iterrows():
        assert preprocess_text(r.tweet) == r.text_clean

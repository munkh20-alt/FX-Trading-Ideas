"""TP2 нь TP1-ээс ямагт хол байх ёстой (mean reversion-д дундаж шугам 2.5R-ээс хол байвал эргэдэг байв)."""
from fivers_bot import data as dm, strategy as st


def test_tp2_is_beyond_tp1():
    seen = 0
    for seed in range(400):
        d1, h4 = dm.synthetic("EURUSD", "forex", seed)[:2]
        for cut in range(0, 60, 6):
            for i in st.analyze_all("EURUSD", "x", "forex", d1, h4.iloc[:len(h4) - cut]):
                assert abs(i.tp2 - i.entry) > abs(i.tp1 - i.entry), (seed, cut, i.setup)
                seen += i.setup == "MEAN_REVERSION"
        if seen >= 2:
            return
    assert seen

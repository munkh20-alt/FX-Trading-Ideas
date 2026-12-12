---
name: weekly-refresh
description: 5ers трэйдинг ботын долоо хоног бүрийн ажил (munkh20-alt/FX-Trading-Ideas) — views/bank_views.json дахь банк ба шинжээчийн дүгнэлтийг шинэчилж PR-аар main руу merge хийх. Бямба гаргийн товлосон ажил эсвэл хэрэглэгч "долоо хоногийн шинэчлэл", "дүгнэлт шинэчил", "weekly refresh" гэхэд ашигла.
---

# Долоо хоногийн шинэчлэл (5ers бот, FX-Trading-Ideas)

Хэрэглэгчтэй **монголоор** харилц. Ажлын хавтас: репогийн үндэс (`fivers_bot/`, `views/`, `config.json` энд байна).
Эцсийн тайланд "санхүүгийн зөвлөгөө биш" гэж заавал дурд.

Энэ репо бол нийтийн сайтын код. Хэрэглэгчийн компьютер цаг бүр main-ийг татаж, шинэ дүгнэлтийг локал бот руу
нэгтгээд сайтыг MT5-ийн үнээр нийтэлдэг. Тиймээс энэ ажил **зөвхөн `views/` доторх файлыг** өөрчилнө. Санаа
гаргах, review хийх шаардлагагүй (сайт цаг бүр санаа гаргадаг, review-г хэрэглэгчийн компьютер хийдэг).

## 1. Бэлтгэл
```bash
git status --short            # цэвэр биш бол эхлээд хэрэглэгчид мэдэгд, үргэлжлүүлэхгүй
git fetch origin main && git checkout -b claude/weekly-YYYYMMDD origin/main   # өнөөдрийн UTC огноо
pip install -q -r requirements.txt
```

## 2. Хуучирсныг гаргаж, шинэчлэх шаардлагатайг тодорхойлох
```bash
python -m fivers_bot prune     # банк >45 хоног, шинжээч >14 хоног → views/bank_views_archive.json руу
```
Дараа нь 28+ хоногтой банкны мөр болон хэрэгсэл бүрийн банкны тоог жагсаа. **Банкны тоо 0 болох эсвэл
ойрын 2 долоо хоногт 0 болох хэрэгслийг түрүүлж** хай. Нэг банк ижил хэрэгсэлд шинэ дүгнэлт гаргавал шинийг
нэмэхэд хангалттай — бот хамгийн сүүлийнхийг л тооцно (`latest_only`).

**Хэрэгслийн нэр:** зөвхөн `config.json` → `instruments[].symbol`-д байгаа нэрийг ашигла. Шинэ хэрэгсэл бүү нэм.
Индексүүд: S&P 500 → `SP500` (US500 биш), DAX → `DAX40` (GER40 биш), Nasdaq 100 → `NAS100`, Dow → `US30`,
Nikkei → `JPN225`, FTSE → `UK100`, Euro Stoxx 50 → `ESXEUR`, CAC 40 → `F40EUR`, ASX 200 → `ASXAUD`, Hang Seng → `HSIHKD`.

## 3. Эх сурвалж — хаанаас, яаж
Эрэмбэ: (1) банкны өөрийн сайт → (2) шууд уншиж огноог шалгаж болох мэдээний сайт → (3) WebSearch-ийн хураангуй.

| Эх сурвалж | Арга | `verified` |
|---|---|---|
| **Nomura** (nomura.co.jp/wealthstyle) — Nikkei→JPN225, S&P500→SP500, USD/JPY, EUR/USD | `curl -s https://www.nomura.co.jp/wealthstyle/article/<NNNN>/` — хажуугийн жагсаалтаас шинэ дугаар ол, эсвэл дугаарыг дараалан шалга. `"datePublished"` ба "メインシナリオ" / "見通し" хүснэгтийг унш | шууд уншсан → `--unverified`-гүй |
| **MUFG** Monthly FX Outlook (`mufgresearch.com/fx/monthly-foreign-exchange-outlook-<month>-<year>/`) | `<table>`-ийг задал. **"Consensus" мөрийг биш, MUFG-ийн өөрийн мөрийг ав.** Хуудсанд огноо байхгүй бол "Spot close" огноо ба URL-ын сараас тогтоож note-д тэмдэглэ | шууд уншсан |
| **ING** (think.ing.com — FX Outlook нийтлэл, `/forecasts/`) | `"datePublished"`, хүснэгтийн мөр | шууд уншсан |
| **Handelsblatt** (DAX, алт — Deutsche Bank г.м.) | `curl -s -A "Mozilla/5.0"`; огноо `2026-..`/`DD.MM.YYYY` | шууд уншсан |
| **Pound Sterling Live** (poundsterlinglive.com) — банкуудын GBP/EUR/USD/AUD/NZD прогноз | `curl -s -A "Mozilla/5.0"`; `"datePublished"`, `<article>` доторх тоо | шууд уншсан |
| **exchangerates.org.uk, fxstreet.com** | Энгийн curl-д **403** буцаадаг. **Хөтчийн дүр эсгэсэн header-ээр тойрохыг бүү оролд** (блоклогддог). WebSearch-ийн хураангуйг ашигла | `--unverified` |
| CNBC, Bloomberg, Kitco, Yahoo | WebSearch хураангуй (сүлжээ хаалттай байж болно) | `--unverified` |

- WebSearch `allowed_domains`-д **reuters.com, ft.com, marketwatch.com-г бүү оруул** — алдаа өгдөг.
- Индекс: JPN225 → Япон хэлээр ("日経平均 年末 予想"), DAX40 → Герман хэлээр ("DAX Prognose Jahresende", DZ Bank, Deka, LBBW, Commerzbank, Berenberg, Handelsblatt), NAS100/US30 → англиар. Банкууд эдгээрт ховор зорилт гаргадаг — олдохгүй бол хэвийн.
- Шинжээч (kind=analyst): СҮҮЛИЙН 7 ХОНОГТ fxstreet.com, forexfactory.com, dailyfx.com, ig.com. FXStreet Forecast Poll-д 1M хандлагыг bias, 1W/1Q-г note-д.
- Банк: СҮҮЛИЙН 14 ХОНОГТ нийтлэгдсэнийг тэргүүлж хай (бот 45 хоног хүртэл хүлээн авна).
- Сүлжээ хаалттай сайт хэрэгтэй бол `get_environment` → `update_environment`-ээр тухайн host-ыг нэмэхийг санал болго (хэрэглэгч зөвшөөрнө).

## 4. ХАТУУ ДҮРЭМ — нэмэх эсэх
Банк/эх сурвалж, **огноо**, **зорилт эсвэл тодорхой чиглэл**, **тухайн нийтлэлийн холбоос** — дөрвүүлээ тодорхой байх ёстой. Дараахыг **НЭМЭХГҮЙ**:
- огноо тодорхойгүй ("late October" г.м.) эсвэл нийтлэлийн холбоос тодорхойгүй;
- эх сурвалжууд хоорондоо зөрчилтэй, гарчиг ба агуулга зөрчилтэй;
- агрегатор хүснэгт (fxbankforecast, naga, primexbt, trading.de, boerse.de, exchangerates.org.uk-ийн консенсус хуудас г.м.);
- зөвхөн нөхцөлт таамаг ("хэрэв … бол", "хүрч болно");
- муж (жишээ нь $3,900–4,500) эсвэл жилийн **дундаж** үнэ — нэг зорилт биш.

Хэзээ ч зохиож, таамаглаж бүү оруул. Давхардуулахгүй. `verified=true` (хэрэглэгч шалгасан) мөрийг бүү өөрчил.
Олон хугацааны зорилт байвал **3 сартай хамгийн ойрыг** `--target` болгож, бусдыг `--note`-д бич.
Нэг өгүүлбэрээр нийтлэлийг тааруулсан бол (жишээ нь "Даваа гарагийн ханш") note-д тэр үндэслэлээ бич.

```bash
python -m fivers_bot add-view --kind bank [--unverified] --source "<банк>" --instrument <SYMBOL> \
  --target <тоо> --horizon <YYYY-MM-DD|3M|12M> --published <YYYY-MM-DD> --url <нийтлэл> \
  --note "<товч; хаанаас; шууд уншсан бол 'Claude <огноо>-нд хуудаснаас шууд уншсан'>"
python -m fivers_bot add-view --kind analyst --unverified --source FXStreet --instrument <SYMBOL> \
  --bias <bullish|bearish|neutral> --horizon <1W|1M|1Q> --published <YYYY-MM-DD> --url <нийтлэл> --note "..."
```
URL нь `config.json` → `trusted_bank_domains` / `trusted_analyst_domains`-д байх ёстой (add-view өөрөө шалгана).

## 5. Шалгалт
```bash
python -m fivers_bot views --no-cot --no-news   # алдаагүй
python -c "import json; json.load(open('views/bank_views.json', encoding='utf-8'))"
git status --short                              # зөвхөн views/bank_views.json (ба views/bank_views_archive.json)
```
`views/`-ээс өөр файл өөрчлөгдсөн эсвэл алдаа гарвал **зогсоож** хэрэглэгчид мэдэгд.

## 6. Commit, PR, merge
- Commit-д attribution мөрүүдийг нэм. Push: `git push -u origin <branch>` (force-гүй).
- GitHub-ийн MCP tool байхгүй — **`gh api` REST** ашигла (`gh pr` ажиллахгүй):
```bash
gh api repos/munkh20-alt/FX-Trading-Ideas/pulls -f title="chore(views): долоо хоногийн банк/шинжээчийн дүгнэлт шинэчлэл YYYY-MM-DD" \
  -f head=<branch> -f base=main -F body=@<pr.md> --jq '.number'
gh api -X PUT repos/munkh20-alt/FX-Trading-Ideas/pulls/<N>/merge -f merge_method=merge -f sha=<HEAD sha> --jq '.merged'
```
- PR тайлбарт: шинжээч/банк тусдаа нэмсэн/архивласан хүснэгт (эх сурвалжийн холбоостой), нэмээгүй зүйл ба шалтгаан.
- Remote branch устгах эрх энэ орчинд байхгүй (403) — оролдохгүй.

## 7. Эцсийн тайлан (монголоор)
Шинжээч/банк тус бүр хэдийг нэмж/архивласан, PR холбоос, ойрын 2 долоо хоногт хуучрах банкны дүгнэлтүүд,
хэрэгсэл бүрийн банкны дүгнэлтийн тоо (**0 байгааг онцолж**), ашигласан эх сурвалжийн холбоосууд,
"санхүүгийн зөвлөгөө биш".

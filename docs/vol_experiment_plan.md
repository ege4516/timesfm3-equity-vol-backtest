# Volatilite Karar Deneyi: Plan ve Ön Kayıt (Pre-registration)

**Tarih:** 2026-12-09. Bu belge, deney **çalıştırılmadan önce** yazıldı. Deney betiği bu dosyanın SHA-256 özetini
sonuç dosyasına kaydeder. Böylece kriterlerin sonuçları gördükten sonra değiştirilmediği doğrulanabilir.

## 1. Soru ve neden

İlk aşamada (3 hisse, 450 pencere) TimesFM 3.0 yön tahmininde ve getiri bantlarında basit yöntemleri geçemedi.
Volatilite tahmininde ise QLIKE'ta EWMA'dan biraz iyi çıktı (2 hissede), ama farklar anlamlı değildi.

**Soru:** TimesFM 3.0 (zero-shot), 5 günlük gerçekleşmiş volatiliteyi, **aynı bilgiye sahip** güçlü klasik
modellerden (HAR ailesi) geniş bir hisse evreninde anlamlı ve ekonomik olarak kayda değer biçimde daha iyi tahmin
ediyor mu?

**Karar:**
- Evet → volatilite ve risk tarafında (vol-hedefleme, VaR) projeye devam.
- Hayır → proje bir metodoloji çalışması olarak kapatılır.

## 2. Evren ve veri

- **Evren:** S&P 100 bileşenleri (Wikipedia "S&P 100" Components tablosu, 21 Eylül 2026 itibarıyla; 101 satır).
  - GOOG çıkarıldı (GOOGL ile aynı şirket).
  - BRK.B, Yahoo'da `BRK-B` olarak geçiyor.
  - Toplam 100 sembol, liste `src/static/sp100_tickers.csv` dosyasında.
  - Hayatta kalma yanlılığı not edilir: bugünün bileşenleri kullanılıyor. Bu yanlılık modellerin göreli
    karşılaştırmasını büyük ölçüde etkilemez.
- **Dönem:** son 10 yıl (mevcut olduğu kadar).
- **Pencereler:** context 256, ufuk 5, adım 5 iş günü; ana projedeki sızıntısız walk-forward kurgusu.
- **Dahil etme kuralları** (sonuçlara bakmadan, yalnız veriye göre):
  1. Veri indirilebildi.
  2. En az 100 değerlendirme penceresi var. Bu kural SNDK ve GEV gibi yeni listelenen hisseleri dışarıda bırakır.
  3. Sıfır aralıklı günlerin (High == Low) oranı ≤ %2.
  4. Birincil analiz için ayrıca bilanço tarihleri alınabildi; bu kanal `full` varyantı ve HAR-X için gerekli.
     Bilanço tarihi alınamayan hisseler yalnızca ikincil karşılaştırmaya girer.

## 3. Hedef değişken: Garman-Klass-Yang-Zhang (GKYZ) varyansı

Günlük varyans:

`s2_t = [ln(O_t/C_{t-1})]^2 + 0.5[ln(H_t/L_t)]^2 - (2ln2 - 1)[ln(C_t/O_t)]^2`

- Gece boşluğunu da içerir.
- H ve L, O ile C'yi kapsayacak biçimde düzeltilir: `H = max(H, O, C)`, `L = min(L, O, C)`.
  Bu düzeltmeyle tahminci negatif olamaz.
- Kapanıştan kapanışa getirinin karesine göre çok daha az gürültülüdür. Bu da testlere güç kazandırır.

5 günlük gerçekleşmiş varyans (değerlendirme hedefi): `RV5_t = sum_{i=1..5} s2_{t+i}`.

TimesFM'in vol kanalı da bu tahmincidir: `rv5 = sqrt(5 günlük s2 toplamı)`. Bunun için `--rv-estimator gkyz`
kullanılır; ana projenin varsayılanı değişmez.

## 4. Modeller

| Model | Bilgi | Açıklama |
|---|---|---|
| **timesfm_full** (birincil) | geçmiş vol ve getiri, VIX/TNX/SPY/hacim, takvim + bilanço tarihleri | TimesFM 3.0 `full` varyantı, RV kanalının h=5 kuantilleri |
| timesfm_full_implied | aynı | Getiri bandından ima edilen varyans: `((q90 - q10) / 2.563)^2` |
| timesfm_uni | yalnız kendi geçmişi | TimesFM 3.0 `uni` varyantı (kovaryatsız) |
| **har_xv_long** (birincil ölçüt) | geçmiş vol + bilanço kuklası + VIX | HAR-XV, tahmin penceresi 1000 güne kadar |
| har_xv | aynı | HAR-X + VIX'ten ima edilen 5 günlük varyans `(VIX/100)^2 · 5/252`, 256 günlük pencere |
| har_x | geçmiş vol + bilanço kuklası | HAR + "önümüzdeki 5 seansta bilanço var" kuklası |
| har | yalnız geçmiş vol | Corsi (2009) HAR, 5 günlük hedefe doğrudan |
| har_x_long | har_x ile aynı | Tahmin penceresi 256 yerine 1000 güne kadar |
| ewma | yalnız geçmiş vol | λ = 0.94, GKYZ günlük varyansı üzerinde, 5 · s2_ewma |

Birincil ölçüt neden `har_xv_long`: HAR'ı TimesFM yerine pratikte kullanan biri onu mevcut tüm geçmiş üzerinde
tahmin ederdi. 256 günlük (yaklaşık 230 örneklik) bir düzey regresyonu volatilite sıçramalarından sonra kararsızlaşabilir.
"Context eşitliği" de gerçek bir bilgi eşitliği değildir, çünkü TimesFM ön eğitimden gelen bilgiyi taşır. Bu yüzden
birincil ölçüt 1000 güne kadar veriyle tahmin edilir; 256 günlük `har_xv` ikincil karşılaştırmadır.

VIX neden ölçütte: Bir DEVAM kararı ek yatırım anlamına gelir. TimesFM'in olası üstünlüğü yalnızca VIX'e
erişiminden geliyorsa, bu "TimesFM iyi" değil "VIX bilgilendirici" demektir; o zaman HAR'a VIX eklemek yeterlidir.
Bu yüzden birincil ölçüt, TimesFM'in gördüğü aynı `^VIX` serisini de içerir.
- Varyans düzeyinde regresyon olduğu için VIX, ima edilen varyans `(VIX/100)^2 · 5/252` olarak girer (HAR-IV yaklaşımı).
- Not: VIX hisseye özgü değil, piyasanın ima edilen volatilitesidir.

**HAR ayrıntıları:**
- Regresyon: `RV5_{s} = b0 + bd·s2_s + bw·mean(s2_{s-4..s}) + bm·mean(s2_{s-21..s}) [+ bx·kukla_s] + e`
- Kestirim yöntemi: OLS, her origin için yalnız context içindeki örneklerle. Örneklerin hedef penceresi tamamen
  origin'e kadar gerçekleşmiş olmalı (`s + 5 ≤ o`), dolayısıyla sızıntı yoktur.
- Negatif veya çok küçük tahminler `0.1 · 5 · aylık ortalama` değerinde tabanlanır.
- Bilanço kuklası takvimden gelir; tarihler önceden bilinir.

**TimesFM'den varyans nokta tahmini:**
- RV kanalının h=5 kuantillerine log-normal moment eşleştirmesi uygulanır:
  `E[V] = q50^2 · exp(2 s^2)`, burada `s = (ln q90 - ln q10) / (2 · 1.2816)`.
- `q10` en az `0.3 · q50` olacak şekilde kırpılır.

**Kalibrasyon (tüm modellere aynı):**
- Sızıntısız ölçek düzeltmesi: `c_k = ortalama(RV / F)`, yalnızca origin_k anında sonucu bilinen pencerelerden
  (genişleyen pencere). İlk 20 pencerede `c = 1`.
- Bu ölçek QLIKE'ı minimize eden sabittir.
- Gerekçe: HAR her pencerede OLS ile zaten kalibre ediliyor, TimesFM zero-shot. Adil karşılaştırma için hepsine aynı
  düzeltme uygulanır.
- **Birincil analiz kalibre edilmiş tahminler** üzerindedir; ham tahminler de raporlanır.
- Tüm modeller aynı pencere kümesinde değerlendirilir (her hissede 21. pencereden itibaren).

## 5. Kayıp, test ve karar kuralı

- **Kayıp:** QLIKE, `RV/F - ln(RV/F) - 1` (birincil); varyansta MSE (ikincil).
- **Ortak origin ızgarası:** Origin'ler SPY'ın işlem takviminden sondan hizalanarak (5 günde bir) belirlenir. Her
  hisse yalnızca bu tarihlerde tahmin yapar. Böylece Yahoo'daki tek günlük bir boşluk bir hissenin origin'lerini
  kaydırıp grupları bölemez. Her tarihte kaç hisse olduğu raporlanır.
- **Havuzlanmış test:**
  1. Her origin tarihinde, hisseler üzerinden kayıp farklarının ortalaması alınır:
     `d_k = mean_i(QLIKE_timesfm - QLIKE_harxvlong)`. Bu adım hisseler arası korelasyonu emer.
  2. Bu zaman serisine Newey-West HAC (Bartlett) uygulanır. Gecikme: `floor(4 · (n/100)^(2/9))`.
  3. Test tek yönlüdür; H1: TimesFM daha düşük kayıp.
- **Oran:** QLIKE oranı da aynı tarih-ortalamalı seriler üzerinden tanımlanır:
  `mean_k(mean_i QLIKE_a) / mean_k(mean_i QLIKE_b)`, her tarihte yalnızca iki modelin de bulunduğu hisselerle.
- **DEVAM kararı için üç koşulun hepsi** sağlanmalı (birincil: kalibre `timesfm_full` - `har_xv_long`):
  1. Havuzlanmış QLIKE oranı `timesfm_full / har_xv_long ≤ 0.97` (en az %3 iyileşme).
  2. Tek yönlü havuzlanmış test `p < 0.05`.
  3. Dahil edilen hisselerin **en az %60**'ında `timesfm_full` ortalama QLIKE'ı `har_xv_long`'dan düşük.
- Koşullardan biri bile sağlanmazsa → **DUR**.
- **Geçerlilik kontrolleri** (karardan önce). Biri bile tutmazsa sonuç **GEÇERSİZ** sayılır ve hata düzeltilip
  yeniden çalıştırılır; örneklem daraltılmaz:
  1. Veri kurallarını geçen hisselerin en fazla %10'unda bilanço tarihi alınamamış olmalı. Fazlası, veri kaynağı
     (rate limit) sorunu sayılır.
  2. Her pencerede gerçekleşen varyans, `rv5[target_end]^2` ile birebir eşit olmalı (assert).
  3. Ham `ortalama(F) / ortalama(RV)` oranı birincil ölçüt `har_xv_long` için [0.5, 2.0] aralığında olmalı. Aralık dışı bir değer
     birim hatasına işaret eder: vol ile varyansın karışması ya da eksik bir ×5, 0.2 veya 5 gibi çarpanlar üretir.
     Tüm modellerin oranı ayrıca raporlanır.
  4. Bilanço tarihi alınamayan bir hissenin `full_noearn` tahmini hiçbir zaman `timesfm_full` havuzuna girmez.
- **İkincil (karar gücü yok, betimleyici):**
  - `timesfm_full` - `har_xv` (256 günlük pencere)
  - `timesfm_full` - `har_x_long` ve `har_x` (VIX'siz ölçütler)
  - `timesfm_uni` - `har` (bilgi eşitliğinde saf zaman serisi becerisi)
  - TimesFM - `ewma`
  - TimesFM - `har_x_long`
  - ima edilen vol - RV kanalı
  - ham - kalibre
  - MSE
  - sektör kırılımı

## 6. Uygulama planı

1. `src/data.py`: GKYZ günlük varyansı (`var_gk`), VIX düzeyi (`vix`), `rv_estimator` seçeneği
   ("close" | "gkyz"), sıfır aralık oranı.
2. `src/vol_models.py`: HAR / HAR-X / HAR-XV / EWMA tahminleri, log-normal moment eşleştirmesi, sızıntısız ölçek
   kalibrasyonu.
3. `src/stats_tests.py`: Newey-West HAC ile havuzlanmış DM (`panel_dm`).
4. `src/vol_experiment.py`: evren döngüsü, dahil etme kuralları, tahminler, kayıplar, karar kuralı, çıktılar.
5. `vol_experiment.py` (CLI): `--universe sp100`, `--tickers`, `--max-tickers`, `--backend`, `--variants`.
6. Grafikler:
   - hisse bazında QLIKE oranı (0.97 eşiği ve 1.0 çizgisiyle)
   - zaman içinde kümülatif havuzlanmış kayıp farkı
7. HTML rapor ve `outputs/vol_experiment/` altında CSV ve JSON çıktıları; karar satırı: **DEVAM / DUR**.

## 7. Testler (deneyden önce)

- GKYZ: elle hesaplanmış değer; H/L düzeltmesinden sonra negatif olmama; özellik önek değişmezliği.
- HAR:
  - bilinen bir HAR sürecinin katsayılarını geri bulma
  - origin sonrası verinin bozulması tahmini değiştirmemeli
  - kukla yalnız takvimden gelmeli
- Kalibrasyon: gelecekteki gerçekleşmelerin bozulması geçmiş ölçekleri değiştirmemeli.
- Log-normal moment eşleştirmesi: tam log-normal kuantillerde `E[V]`'yi geri bulmalı.
- Havuzlanmış DM:
  - özdeş kayıplarda p = 1
  - sabit üstünlükte anlamlı sonuç
  - işaret simetrisi
- Karar kuralı: sınır durumları (0.97, %60, p = 0.05).
- Uçtan uca: mock model ve sentetik 3 hisseyle tüm çıktılar.

## 8. Sınırlamalar (önceden kabul edilenler)

- Bugünün S&P 100 bileşenleri kullanılıyor (hayatta kalma yanlılığı).
- Bilanço tarihleri yfinance'in gerçekleşen tarihleridir; önceden bilindikleri varsayılır.
- HAR-XV bilanço kuklası ve VIX içerir. TimesFM ise ek olarak TNX/SPY/hacim ve diğer takvim kanallarını görür; bu
  kalan bilgi farkı TimesFM lehinedir.
- Tek bir ufuk (5 gün) ve tek bir context uzunluğu (256) önceden seçildi; başka ayarlar denenmeyecek.
- Uygulama: hisse sonuçları tek tek diske yazılır. Yarıda kesilen bir çalıştırma veri, bilanço ve tahmin
  önbelleklerinden devam eder.

## 9. Dondurmadan önceki ön çalıştırma ve sapmalar

**Ön çalıştırma (dondurmadan önce, şeffaflık için).** Kod, 3 gerçek hisseyle (AAPL, ABBV, ABT) bir kez uçtan uca
çalıştırıldı. Amaç veri ve birim sorunlarını yakalamaktı.
- Bu çalıştırma birincil sonucu da 3 hisse için gösterdi: oran 0.88, p = 0.02. Bu hisseler tam evrende de yer alır.
- Ön çalıştırmadan sonra karar kriterlerine (0.97 / p < 0.05 / %60) ve metriklere **dokunulmadı**.
- Değişiklik 1, birim kontrolünün aralığı: [0.80, 1.25] yerine [0.5, 2.0]. Ön çalıştırmada `har_xv`'nin ham
  yanlılığı 1.20 çıktı. EWMA'nın 1.00 çıkması birimlerin doğru olduğunu gösteriyor; HAR'ın 256 günlük OLS tahmini
  biraz yukarı sapıyor. Dar aralık birim hatasını değil, HAR'ın bu bilinen sapmasını yakalayacaktı.
- Değişiklik 2, birincil ölçüt `har_xv` yerine `har_xv_long` oldu. Ön çalıştırma, 256 günlük HAR-XV'nin zayıf
  olduğunu gösterdi: MSE'si TimesFM'inkinin yaklaşık 4 katı, ham yanlılığı 1.20. 1000 günlük HAR'a karşı TimesFM'in
  üstünlüğü 0.96 orana ve p = 0.21'e geriledi. Bu değişiklik **DEVAM kararını zorlaştırır**. Sonuçlar görüldükten
  sonra savunulabilecek tek yön budur.

**Sapmalar.** Gerçek (tam evren) çalıştırmadan sonra bu belgede yapılan her değişiklik, gerekçesiyle buraya yazılır.

- (henüz yok)

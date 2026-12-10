# Volatilite Karar Deneyi: Sonuçlar (2026-12-09)

> **Güncelleme (2026-12-10).** Ön kayıtlı karar DEVAM'dı. Sonradan yapılan log-HAR analizi (bölüm 7, ön kayıtlı
> değil) bu kararın pratik anlamını tersine çeviriyor:
> - VIX içermeyen log-HAR-X'e karşı bile TimesFM'in anlamlı bir avantajı yok (oran 0.96, p = 0.28). Bu
>   karşılaştırmada TimesFM'in bilgisi daha fazla.
> - Log ölçeğinde kurulmuş HAR-XV (bilanço kuklası + VIX düzeyi, 1000 gün), TimesFM'den yaklaşık %7 daha iyi;
>   TimesFM 9 yılın 8'inde geride.
>
> Önceki "%9 avantaj", HAR'ın düzey ölçeğinde kurulmasından kaynaklanan bir yapay sonuçtu. Volatilite yönü için
> pratik sonuç: **DUR**.

- **Ön kayıt:** `docs/vol_experiment_plan.md`, SHA-256 `272e6a8717e56fcc672bcae7c83f074e4161628e437cbe18d4efba2d3803d259`.
  Sonuç dosyası (`outputs/vol_experiment/summary.json`) aynı özeti kaydetti. Belge çalıştırmadan sonra değişmedi.
- **Veri:** 10 yıl, bitiş 2026-12-08. 430 origin tarihi, tarih başına 96–98 hisse.

## 1. Ön kayıtlı karar: DEVAM

- **Evren:** 100 sembol.
  - 98'i veri kurallarını geçti. GEV (83 pencere) ve SNDK (39 pencere) 100 pencere kuralıyla dışarıda kaldı.
  - 98 hissenin hepsinde bilanço tarihleri alındı.
- **Birincil karşılaştırma:** kalibre QLIKE, TimesFM `full` ile HAR-XV (1000 gün).

| Kriter | Değer | Gereken | Sonuç |
|---|---|---|---|
| Havuzlanmış QLIKE oranı | 0.601 | ≤ 0.97 | geçti |
| Tek yönlü p (Newey-West, 5 gecikme) | 0.0007 | < 0.05 | geçti |
| TimesFM'in daha iyi olduğu hisse oranı | %86.7 (98 hisse) | ≥ %60 | geçti |

- **Geçerlilik kontrollerinin hepsi geçti:**
  - bilanço tarihi alınamayan hisse oranı %0
  - gerçekleşen varyans özdeşliği sağlandı
  - birincil ölçütün ham yanlılığı 1.08

## 2. Uyarı: birincil ölçüt beklenenden zayıf çıktı

HAR-XV (1000 gün), VIX içermeyen kardeşi HAR-X (1000 gün)'den belirgin biçimde kötü. QLIKE oranı 1.51, yani
%51 daha yüksek kayıp; hisselerin yalnızca %24'ünde daha iyi.

**Teşhis (sonradan yapıldı):**
- 2023'te 1000 günlük tahmin penceresi 2020 COVID dönemini içeriyor (VIX 80). Düzey regresyonu VIX ve HAR
  katsayılarını bu dönemin birkaç uç noktasına göre kararsız tahmin ediyor.
- VIX düşükken hisseye özgü volatilite yükseldiğinde tahmin tabana çöküyor. Örnek: RTX, 2023-07-20.
  HAR-X-1000 tahmini 0.00196, HAR-XV-1000 tahmini 0.000054, gerçekleşen 0.0183. QLIKE kaybı 329.
- En kötü %1 pencere, fazla kaybın %47'sini üretiyor. Fazla kaybın büyük kısmı 2023'ten geliyor.

Bu bir kod hatası değil, model belirtiminin zayıflığı. Ama sonucu şöyle okumak gerekir: **0.60 oranı TimesFM'in
avantajını abartır.**

## 3. Sağlamlık: en güçlü klasik ölçüte karşı

Ön kayıtlı ikincil karşılaştırmalar (kalibre QLIKE; oran < 1 ise TimesFM daha iyi):

| Karşılaştırma | Oran | Tek yönlü p | Kazanma |
|---|---|---|---|
| TimesFM full - **HAR-X (1000 gün)**, en güçlü HAR | **0.906** | **0.026** | **%81** |
| TimesFM full - HAR-XV (256 gün) | 0.767 | <0.001 | %93 |
| TimesFM full - HAR-X (256 gün) | 0.842 | 0.002 | %95 |
| TimesFM full - EWMA | 0.678 | <0.001 | %100 |
| TimesFM uni - HAR (ikisi de kovaryatsız) | 0.852 | <0.001 | %100 |
| TimesFM full - HAR-XV 1000 (MSE) | 0.723 | 0.218 | %76 |

En güçlü ölçüt HAR-X-1000 birincil olsaydı karar yine **DEVAM** olurdu: 0.906 ≤ 0.97, p = 0.026 < 0.05,
%81 ≥ %60. Avantaj yalnızca kuyruktaki pencerelerden de gelmiyor. HAR-X-1000'e göre ham QLIKE'ın ortalaması %11,
medyanı %10 daha düşük.

**Bu rakamı okurken üç not:**
- p = 0.026, düzeltme yapılmamış yaklaşık 12 ikincil karşılaştırmadan biridir.
- TimesFM'in HAR-X-1000'e karşı en büyük yıllık avantajı da 2023'tedir (oran 0.807). Bu ölçüt de COVID dönemini
  kapsayan 1000 günlük pencereyi kullandığı için, bu avantajın bir kısmı aynı mekanizmadan gelebilir.
- Tüm HAR varyantları, tabanlı (aylık ortalamanın %10'u) düzey OLS regresyonudur. Düzey HAR'ın QLIKE altında zayıf
  kaldığı bilinir. QLIKE için olağan güçlü ölçüt olan log-HAR test edilmedi. Bu yüzden yaklaşık %9'luk avantaj,
  TimesFM'in klasik modellere üstünlüğü için kesin bir değer değil, bir **üst sınır** olarak okunmalıdır.

## 4. Zaman içinde (sonradan yapıldı, betimleyici)

TimesFM full ile HAR-X (1000 gün), yıl bazında:

| Yıl | Oran | p | Kazanma |
|---|---|---|---|
| 2018 | 0.880 | 0.021 | %79 |
| 2019 | 1.027 | 0.692 | %47 |
| 2020 | 0.788 | 0.168 | %88 |
| 2021 | 0.877 | 0.004 | %72 |
| 2022 | 0.956 | 0.109 | %65 |
| 2023 | 0.807 | <0.001 | %84 |
| 2024 | 0.932 | 0.132 | %63 |
| 2025 | 0.987 | 0.426 | %52 |
| 2026 | 1.037 | 0.824 | %40 |

Avantaj 2018–2023'te belirgin, **2025–2026'da yok**. İki olası açıklama var; ikisi de doğrulanmadı:
1. Rejim farkı.
2. Ön eğitim verisi örtüşmesi (kontaminasyon). Hugging Face model kartına göre ön eğitim verisi şunlardan oluşur:
   GiftEvalPretrain (fev-bench ile örtüşen veri setleri çıkarılmış), Wikimedia Pageviews ve Google Trends.
   GiftEvalPretrain'in ABD hisse serileri içerip içermediği doğrulanmadı. İçeriyorsa model bu dönemin bir kısmını
   görmüş olabilir. En yeni veride avantajın kaybolması bu ihtimalle uyumludur, ama tek başına kanıt değildir.

## 5. Ne anlama geliyor

- Ön kayıtlı kurala göre volatilite yönü **devam etmeye değer**.
- Ancak gerçekçi etki küçük: en güçlü klasik ölçüte karşı yaklaşık %9 QLIKE iyileşmesi; log-HAR denenmediği için
  bu bir üst sınırdır. İyileşme son iki yılda görünmüyor.
- `outputs/vol_experiment/report.html` ve oradaki grafikler, ön kayıtlı birincil ölçüte (zayıf çıkan HAR-XV-1000)
  karşı üretildi ve bu uyarıyı içermez. Yorum için bu belge esas alınmalı.
- **En önemli sonraki test, ileriye dönük değerlendirme.** Modelin eğitim verisinde olamayacak günlerde (bugünden
  sonra) her hafta tahmin kaydedilir ve birkaç ay sonra aynı kurallarla değerlendirilir. Bu, kontaminasyon şüphesini
  ortadan kaldıran tek temiz testtir.
- **Ekonomik değer de ayrıca test edilmeli:** Garman-Klass tabanlı TimesFM volatilitesiyle vol-hedefleme ve VaR,
  HAR-X-1000'e karşı. İlk aşamada (3 hisse, kapanış-kapanış RV) EWMA tabanlı vol-hedefleme daha iyi çıkmıştı.
- **Lisans:** TimesFM 3.0 ağırlıkları ticari kullanıma kapalı.

## 6. Uygulama notları

- **Çalıştırma biçimi:** Arka plandaki ilk çalıştırma, sistemde bellek azaldığı için Claude Code tarafından durduruldu
  (4 hisse tamamlanmıştı). Deney ön planda, 7.5 dakikalık parçalar halinde ve kaldığı yerden devam ederek tamamlandı.
  - Tüm hisselerin aynı veriyi görmesi için bitiş tarihi 2026-12-08'e sabitlendi.
  - İlk parça `--fresh` ile başladı; önceki 4 hisse de yeniden hesaplandı.
- **Çalıştırma sırasında düzeltilen hata:** Split hacim düzeltmesi tamsayı sütuna ondalık yazıyordu; pandas 3 bunu
  reddedip CMCSA'da hata verdi. Hata yalnızca düzeltmenin tetiklendiği hisseleri etkiliyordu; tamamlanmış sonuçlar
  değişmedi. Bir regresyon testi eklendi.
- **Dondurmadan önceki değişiklikler:** 3 hisselik ön çalıştırmadan sonra yapılan iki değişiklik (birim kontrolü
  aralığı ve birincil ölçüt) ön kayıt belgesinin 9. bölümünde yazılıdır.

## 7. Sonradan analizler (2026-12-10, ön kayıtlı değil)

### 7.1 Ön eğitim verisi örtüşmesi

Hugging Face model kartı ön eğitim verisini şöyle listeliyor:
- GiftEvalPretrain (fev-bench ile örtüşenler çıkarılmış)
- Wikipedia sayfa görüntülenmeleri (Kasım 2023'e kadar)
- Google Trends (2022 sonuna kadar)
- "sentetik ve artırılmış veri"

GIFT-Eval makalesinin ön eğitim tablosuna göre finans ve ekonomi kısmı M1/M3/NN5/Tourism/CIF2016/FRED-MD, Bitcoin ve
GoDaddy'den oluşuyor; hisse senedi verisi yok. Bu tablo makalenin model özetinden okundu, kelimesi kelimesine
doğrulanmadı. Sentetik ve artırılmış veri tanımlanmamış.

Sonuç: Adı geçen kaynaklarda ABD hisse verisi yok. Doğrudan örtüşme olası görünmüyor, ama tamamen dışlanamaz.

### 7.2 Log-HAR ölçütleri

Bölüm 3'te ön görülen sınırlama burada test edildi. Log-HAR modelleri, deneyin kaydettiği pencerelerin aynısına
eklendi:
- Hizalama doğrulandı: origin tarihleri, gerçekleşen varyans ve HAR-X (1000 gün) tahminleri yeniden hesaplanıp
  kayıtlı değerlerle birebir eşleştirildi.
- Kalibrasyon ve havuzlanmış test, ön kayıttakiyle aynı.

| Model (kalibre QLIKE, düşük = iyi) | QLIKE | Ham yanlılık |
|---|---|---|
| **log-HAR-XV, 1000 gün** (bilanço + VIX) | **0.202** | 0.95 |
| TimesFM full | 0.216 | 1.09 |
| log-HAR-X, 1000 gün (bilanço) | 0.225 | 0.90 |
| HAR-X, 1000 gün (düzey) | 0.238 | 1.01 |
| log-HAR, 1000 gün | 0.289 | 0.88 |
| log-HAR, 256 gün | 0.308 | 0.98 |
| HAR-XV, 1000 gün (düzey; ön kayıtlı birincil ölçüt) | 0.359 | 1.08 |

| Karşılaştırma | Oran | p (TimesFM daha iyi) | TimesFM'in daha iyi olduğu hisse |
|---|---|---|---|
| TimesFM - log-HAR-XV-1000 (kalibre) | 1.069 | 0.97 | %26 |
| TimesFM - log-HAR-XV-1000 (ham) | 1.071 | 0.95 | %23 |
| TimesFM - log-HAR-XV-1000 (MSE) | 1.797 | 0.89 | - |
| TimesFM - log-HAR-X-1000 (kalibre) | 0.959 | 0.28 | %65 |
| TimesFM - log-HAR-1000 (bilanço ve VIX yok) | 0.748 | <0.001 | %100 |

Yıl bazında TimesFM ile log-HAR-XV-1000 karşılaştırması:

| Yıl | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 |
|---|---|---|---|---|---|---|---|---|---|
| Oran | 1.06 | 1.16 | 0.85 | 1.14 | 1.18 | 1.20 | 1.09 | 1.15 | 1.05 |

TimesFM yalnızca 2020'de daha iyi; diğer 8 yılda geride.

Notlar:
- En iyi log-HAR, 4 varyant arasından örneklem içi QLIKE'a göre seçildi. Bu seçim ölçütün lehinedir. Ancak seçilen
  model, ön kayıtlı birincil ölçütün (HAR-XV, 1000 gün) birebir log karşılığıdır: aynı bilgi, aynı pencere, yalnızca
  log ölçeği. Bu yüzden keyfi bir seçim değildir.
- Düzey ölçeğinde VIX, HAR'ı bozuyordu (oran 1.51). Log ölçeğinde ise iyileştiriyor: log-HAR-XV ile log-HAR-X
  karşılaştırmasında oran 0.90, p = 0.014, %96 kazanma. Bu, ima edilen volatilitenin bilgilendirici olduğunu söyleyen
  literatürle uyumlu.

### 7.3 Sonuç

- **Önceki avantaj yapaydı.** Ön kayıtlı DEVAM kararı ve bölüm 3'teki "%9 avantaj", düzey ölçeğinde kurulmuş HAR
  ölçütlerinin zayıflığından kaynaklanıyordu.
- **Asıl dayanak: VIX içermeyen log-HAR-X (1000 gün).** Bu ölçüt yalnızca geçmiş volatiliteyi ve bilanço tarihlerini
  görür; TimesFM bunlara ek olarak VIX/TNX/SPY/hacim değişimlerini de görür. Bu model "en iyi" diye seçilmedi.
  TimesFM ona karşı da anlamlı avantaj göstermiyor: kalibre oran 0.959 (p = 0.28), ham oran 0.949 (p = 0.32).
  Bu sonuç, aşağıdaki VIX ve model seçimi uyarılarından bağımsızdır.
- **Log-HAR-XV TimesFM'den daha iyi.** Avantajı ham ve kalibre tahminlerde, 9 yılın 8'inde görülüyor. Bilgi kümeleri
  birebir aynı değil: TimesFM VIX'in pencere içinde normalize edilmiş log değişimlerini görür, VIX düzeyini görmez.
  Log-HAR-XV ise VIX düzeyini (ima edilen varyans) kullanır. TimesFM'e VIX düzeyini vermek test edilmedi.
- **Veri örtüşmesi sorusu önemini yitirdi.** TimesFM, örtüşmenin olabileceği erken yıllarda da güçlü ölçütü
  geçemiyor.
- **Durma kuralı önceden söylenmişti.** Adım 2'ye başlamadan önce "TimesFM log-HAR'ı geçemezse volatilite yönü de
  kapanır" kuralı açıkça belirtilmişti. Analiz sonradan yapıldı, ama durma kuralı sonuçlar görülmeden konmuştu.
- **Pratik sonuç:**
  - TimesFM 3.0 (zero-shot), bu evrende ve bu ufukta ne getiri yönünde ne volatilitede, iyi kurulmuş klasik
    modellere üstün değil.
  - Volatilite yönü için karar: **DUR**.
  - Deneyin yan ürünü log-HAR-XV; ücretsiz, hızlı ve ticari kullanıma açık. Test edilen modeller arasında en iyisi
    (4 log-HAR varyantı arasından örneklem içinde seçildi). `src/vol_models.py` içinde hazır.
- Bu bölüm ön kayıtlı değildir; ön kayıtlı karar kayıtta olduğu gibi duruyor.

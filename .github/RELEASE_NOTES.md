## SubwayRL

**Kurulum:** Aşağıdaki `SubwayRL-x.y.z.apk` dosyasını telefona indir ve kur (bilinmeyen kaynaklardan yüklemeye izin vermen gerekebilir). 0.3.0'dan itibaren tüm sürümler aynı anahtarla imzalanır ve birbirinin üzerine kurulur. 0.1.0/0.2.0 kuruluysa bir kereliğine eski uygulamayı kaldır.

Kullanım adımları için [README](https://github.com/Begenc2005/subway_rl#readme). PC tarafı için repoyu indir (`pc/` klasörü).

### Son değişiklikler
- Swipe kalibrasyonu (`python -m subway_rl calibrate`): kalibre edilen geometri `export`/`deploy` ile uygulama moduna da geçer
- Uygulama modu her bölümü telefona kaydeder (süre, swipe sayısı, çıkarım süresi, karar gecikmesi); PC'de `python -m subway_rl phone-stats`
- `doctor` artık kare gecikmesini ölçer (zaman damgalı PING)
- Eğitim kaldığı yerden devam eder (`train-bc`)

Gereksinim: Android 8.0+, arm64 veya armv7 telefon.

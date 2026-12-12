# SubwayRL: gerçek Subway Surfers'ı oynamayı öğrenen ajan

Bu proje, **gerçek Android telefonda çalışan gerçek Subway Surfers oyununu** ekran görüntüsüne bakarak oynamayı öğrenen bir yapay zekâ ajanıdır. Oyunun içine hiçbir müdahale yoktur: ajan sadece ekranı görür ve parmakla yapılan swipe hareketlerini taklit eder.

Uygulamanın iki modu vardır:

| Mod | Ne yapar | Nerede çalışır |
|---|---|---|
| **Öğrenme modu** | Telefon ekranı PC'ye akar. PC insan oyununu kaydeder, modeli eğitir, ajanı oynatır, müdahale (DAgger) ve pekiştirmeli öğrenme (PPO) yapar. | Telefon + PC (USB) |
| **Uygulama modu** | Eğitilmiş model telefona yüklenir. Oyunun üstündeki **"AI"** düğmesine dokununca ajan kendi kendine oynar, ölünce oyunu otomatik yeniden başlatır. | Sadece telefon |

---

## Neden bu yöntem? (tezde savunma için)

Gerçek oyun **hızlandırılamaz ve paralel çalıştırılamaz**: saatte en fazla ~72.000 karar adımı (20 Hz). Sıfırdan, sadece piksellerden pekiştirmeli öğrenme (saf RL) milyonlarca adım ister, yani haftalar sürer ve sonuç garanti değildir. Bu yüzden proje, **güvenilir şekilde çalıştığı bilinen üç aşamalı bir yöntem** kullanır (OpenAI VPT ve AlphaStar'daki yaklaşımın küçük ölçekli bir versiyonu):

1. **Taklit öğrenme (Behavior Cloning, BC):** Sen birkaç saat oynarsın, ajan seni taklit etmeyi öğrenir.
2. **DAgger (insan müdahalesi):** Ajan oynar, hata yapacakken sen telefonda swipe yaparak düzeltirsin. Ajan kendi hatalarından öğrenir. BC'nin en büyük zayıflığı olan "hata birikmesi" böyle çözülür.
3. **PPO ile pekiştirmeli öğrenme:** Ajan gerçek ödülle (hayatta kalma süresi) kendi kendine gelişir. Politikanın çökmesini önlemek için BC politikasına KL cezası uygulanır.

Ayrıca küçük bir **durum sınıflandırıcısı** (CNN) ekranın "oynuyor / öldü / skor ekranı / menü" durumunu tanır. Bu sınıflandırıcı ölümü algılar (RL ödülü için), oyunu otomatik yeniden başlatır ve eğitim verisinden menü karelerini ayıklar.

Ayrıntılar için: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) · Protokol: [docs/PROTOCOL.md](docs/PROTOCOL.md) · Tez planı: [docs/TEZ.md](docs/TEZ.md)

---

## Gerekenler

- **Android telefon** (Android 8.0+), Subway Surfers yüklü, USB kablosu
- **PC** (Windows, Linux ya da macOS), Python 3.10+
- Eğitim için **NVIDIA GPU önerilir** (yoksa CPU ile de çalışır ama yavaş). Kayıt ve oynatma için orta seviye bir PC yeterlidir.
- PC'de **adb** ([Android platform-tools](https://developer.android.com/tools/releases/platform-tools)) kurulu ve PATH'te olmalı

## Kurulum

### 1. Telefon uygulaması

- **[Releases sayfasından](https://github.com/Begenc2005/subway_rl/releases/latest)** en son `SubwayRL-x.y.z.apk` dosyasını telefona indir ve kur (ya da `android/` klasörünü Android Studio ile derle).
- 0.3.0'dan itibaren tüm APK'lar aynı anahtarla imzalanır, yeni sürüm eskisinin üzerine kurulur. Daha önce 0.1.0/0.2.0 kurduysan bir kereliğine eski uygulamayı kaldır.
- Telefonda **Geliştirici seçenekleri → USB hata ayıklama** açık olmalı.
- Uygulamayı aç ve şu iki izni ver:
  - **Erişilebilirlik servisi:** "SubwayRL Ajan". Ajanın swipe yapabilmesi için gerekli; ekran içeriğini okumaz.
  - **Diğer uygulamaların üzerinde gösterme:** "AI" düğmesi için.

### 2. PC tarafı

```bash
cd pc
python -m venv .venv
# Windows: .venv\Scripts\activate     Linux/mac: source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu121   # GPU varsa (yoksa: pip install torch)
pip install -e .
```

### 3. Bağlantıyı kontrol et

Telefonda uygulamayı aç ve **"Öğrenme modunu başlat"** düğmesine bas. Ekran yakalama izninde **"Tüm ekran"** seçeneğini seç (Android 14+ "tek uygulama" da sunar; iki modda da hep aynı seçeneği kullan) ve "Şimdi başlat" de. Ardından PC'de:

```bash
python -m subway_rl doctor
```

`HER ŞEY HAZIR`, yaklaşık 20 fps ve kare gecikmesi (yakalama → PC) görmelisin. USB ile tipik değer 20-60 ms'dir.

### 4. Swipe kalibrasyonu (5 dk, bir kez)

Ajanın gönderdiği swipe'ların oyunda doğru algılandığından emin ol:

```bash
python -m subway_rl calibrate
```

Oyunu başlat. Pencerede `a`/`d`/`w`/`s` tuşlarına basınca karakter **tek şerit** kaymalı ya da **bir kez** zıplamalı/eğilmeli. `t` ile otomatik test yapılır. Kaymıyorsa `+`, iki şerit kayıyorsa `-` tuşuna bas; `p` ile kaydet. Bu ayar sonraki `export`/`deploy` ile uygulama moduna da geçer.

---

## Adım adım eğitim

Bütün komutlar `pc/` klasöründe çalıştırılır. Veriler ve modeller `pc/workspace/` altında tutulur.

### Adım 1: Durum sınıflandırıcısı (~15 dk)

```bash
python -m subway_rl collect-states
```

Açılan pencerede telefon ekranını görürsün. Oyunun her ekranındayken ilgili tuşa bas, kareler o etiketle kaydedilir:

| Tuş | Durum | Ne zaman |
|---|---|---|
| `1` | PLAYING | Karakter koşarken (en az 3-4 dakika, farklı haritalar/saatler) |
| `2` | SAVE_ME | Ölünce çıkan "Save me / devam et" ekranı |
| `3` | GAME_OVER | Skor / görev sonuç ekranı |
| `4` | MENU | Ana menü ("Tap to play") |
| `5` | OTHER | Reklam, mağaza, pop-up vb. |
| `0` | — | Kaydı durdur |

- **Sol tık:** telefona dokunur (menülerde PC'den gezinebilirsin).
- **Sağ tık:** o noktayı, seçili ekran için **otomatik dokunma noktası** olarak kaydeder (`taps.json`). Örnek: `3`'e bas, skor ekranındaki "Oyna" düğmesine sağ tıkla. SAVE_ME, GAME_OVER ve MENU için mutlaka birer nokta kaydet.

```bash
python -m subway_rl train-states      # %98+ doğruluk beklenir
```

### Adım 2: İnsan oyununu kaydet (en önemli adım)

```bash
python -m subway_rl record --minutes 20
```

Telefonda **normal şekilde** oyna. Swipe'ların `adb getevent` ile otomatik okunur (root gerekmez). Ne kadar çok ve iyi oynarsan ajan o kadar iyi olur:

- **Hedef: toplam 3-5 saat** (20'şer dakikalık oturumlar halinde)
- Farklı haritalarda, hızlarda oyna; hoverboard (çift dokunma) da kaydedilir
- Kötü oynadığın oturumları `workspace/data/sessions/` altından silebilirsin
- **Sadece swipe ile oyna, gereksiz swipe yapma.** Ajan her hareketini taklit eder; "boşuna" sağa sola kaymak, iki kez zıplamak gibi alışkanlıklar ajana da geçer. Simülatörde tutarsız gösterim verisi ajanı tamamen bozdu (bkz. docs/ARCHITECTURE.md, kapalı döngü analizi).
- **Ajan doğru anda tepki vermeyi senin zamanlamandan öğrenir:** engellere son ana bırakmadan, rahat bir mesafede tepki ver.
- Deneysel: `record --disturb 4` ortalama her 4 sn'de bir rastgele swipe gönderir, sen düzeltirsin (DART). Böylece "hatadan kurtulma" örnekleri toplanır. Simülatörde ek fayda göstermedi; tezde ablation olarak denenebilir.

> **İpucu: telefonu uçak modunda kullan** (USB bağlantısı internet istemez). Çevrimdışı Subway Surfers reklam ve çoğu açılır pencereyi göstermez; böylece ölümden sonraki otomatik yeniden başlatma (taps.json) her seferinde aynı ekranlardan geçer. Bu, hem kayıt hem DAgger/PPO hem de uygulama modu için geçerlidir.

### Adım 3: Taklit öğrenme

```bash
python -m subway_rl label            # kayıtlara durum etiketi koy
python -m subway_rl train-bc --epochs 24
python -m subway_rl train-bc --init workspace/models/policy_bc.pt --lr 3e-4 --epochs 3 \
    --out workspace/models/policy_ft.pt     # düşük öğrenme oranlı ince ayar
```

Simülatörde en büyük kazancı bu iki adım verdi: her epoch'ta verinin **tamamından** geçen uzun bir eğitim (`--max-steps` verme) ve ardından düşük öğrenme oranlı kısa bir ince ayar. GPU'da (Colab T4) ajan 28 sn'den 43-51 sn'ye çıktı (uzman 104 sn); model boyutunu büyütmek fayda getirmedi. Ayrıntılar: docs/ARCHITECTURE.md, "Simülatör doğrulaması 3". `play`, `dagger`, `ppo` ve `export` komutları varsa otomatik olarak sırasıyla `policy_ppo.pt`, `policy_ft.pt`, `policy_bc.pt` modelini kullanır.

Önemli metrik **olay-F1**'dir (doğru swipe'ı ±2 kare içinde bulma oranı). Eğitim yarıda kesilirse (elektrik, bilgisayar kapanması) aynı komutu tekrar çalıştır: her epoch sonunda kaydedilen durumdan devam eder.

### Adım 4: Ajanı test et (PC'den)

```bash
python -m subway_rl play --episodes 50
```

Bölüm süreleri çok değişkendir (simülatörde standart sapma ≈ ortalama). İki modeli karşılaştırırken her biri için **en az 50 bölüm** kullan; 10 bölümle yapılan karşılaştırmalar yanıltıcıdır.

### Adım 5: DAgger, yani ajanın hatalarını düzeltmek

```bash
python -m subway_rl dagger --episodes 20
python -m subway_rl train-bc --init workspace/models/policy_bc.pt --lr 3e-4 --epochs 3 --dagger-weight 3 \
    --out workspace/models/policy_dagger1.pt
python -m subway_rl play --model workspace/models/policy_dagger1.pt --episodes 50
```

Ajan oynarken hata yapacağını görürsen telefonda **kendin swipe yap**. Senin hareketin ajanın hareketinin önüne geçer ve "doğru cevap" olarak kaydedilir. Varsayılan etiketleme (`--dagger-mode windows`, HG-DAgger) sadece müdahalelerinin çevresindeki kareleri kullanır.

Dürüst not: simülatörde DAgger, aynı ince ayarı yapan kontrole göre anlamlı bir iyileşme göstermedi (bkz. docs/ARCHITECTURE.md, "Simülatör doğrulaması 2"). Gerçek oyunda işe yarayıp yaramadığını şöyle anla:
- `dagger` sonunda yazan **müdahale/dk** değeri turdan tura düşmeli.
- Karşılaştırmayı her zaman **kontrol** modeliyle yap: aynı `train-bc --init ... --lr 3e-4 --epochs 3` komutunu DAgger oturumları olmadan çalıştır (ek eğitimin kendisi de iyileştirir).
- Müdahale sıklığı düşmüyorsa daha fazla DAgger turu yerine daha fazla normal kayıt topla.

### Adım 6: Pekiştirmeli öğrenme (PPO)

```bash
python -m subway_rl ppo --init workspace/models/policy_ft.pt --iters 40 --lr 3e-5
```

Ajan kendi kendine oynar, ölür, yeniden başlar ve hayatta kalma ödülüyle gelişir. Bu adım uzun sürer (saatler), gece boyunca çalışabilir.

- Çıktıdaki **KL_bc** değerini izle: simülatörde KL ~0.01'i geçince performans düştü. Geçerse durdur ya da `--lr` değerini düşür.
- Eğitim içindeki bölüm ortalamaları çok gürültülüdür. Kararı her zaman `play --episodes 50` ile, PPO öncesi modelle karşılaştırarak ver.
- Simülatörde düzeltilmiş PPO tabanı 43.1'den 48.5 sn'ye çıkardı (anlamlı değil, p=0.16). Asıl kazanç BC adımından geliyor.

### Adım 7: Telefona yükle (Uygulama modu)

```bash
python -m subway_rl export
python -m subway_rl deploy           # telefon Öğrenme modundayken
```

Sonra telefonda Öğrenme modunu durdur, **"Uygulama modunu başlat"** de, Subway Surfers'ı aç ve **"AI"** düğmesine dokun.

Uygulama modu her bölümü telefona kaydeder (süre, swipe sayısı, çıkarım süresi, karar gecikmesi). Tez için bu sonuçları PC'ye çek:

```bash
python -m subway_rl phone-stats                       # tüm bölümler
python -m subway_rl phone-stats --since "2026-12-10 18:00"
```

### Sonuç raporu (tez için)

```bash
python -m subway_rl report           # workspace/results/REPORT.md + grafikler
```

---

## GPU'da simülatör deneyi (Google Colab)

[`notebooks/gpu_experiment.ipynb`](notebooks/gpu_experiment.ipynb) dosyasını Colab'da aç (GitHub'dan: `colab.research.google.com/github/Begenc2005/subway_rl/blob/main/notebooks/gpu_experiment.ipynb`), çalışma ortamını T4 GPU yap ve hücreleri çalıştır. `pc/scripts/gpu_experiment.py` her aşamanın sonucunu kaydeder; `--stages`, `--widths`, `--base` ile kısıtlı GPU süresine göre ayarlanabilir. Ücretsiz Colab hesabında GPU kotası ~4-5 saatte doluyor.

Sonuçları karşılaştırmak için: `python scripts/compare.py cpu:../docs/results/cpu gpu:/content/run/results --base cpu:eval_big_policy_control_ft`

## Telefon olmadan deneme: simülatör

Tüm boru hattı, aynı arayüze sahip bir mini Subway simülatöründe uçtan uca çalışır:

```bash
python -m subway_rl sim-pipeline            # tam (GPU ile ~1 sa, 2 çekirdekli CPU ile ~5-6 sa)
python -m subway_rl sim-pipeline --quick    # hızlı duman testi
python -m subway_rl --sim play --episodes 5 # tek komutlar da --sim ile çalışır
```

## Yeni sürüm yayınlama

`android/app/build.gradle.kts` içinde `versionCode` ve `versionName` değerlerini yükselt, `.github/RELEASE_NOTES.md` dosyasını güncelle ve `main`'e push et. GitHub Actions APK'yı derler ve o sürüm için Releases sayfasına ekler (`.github/workflows/release.yml`). İstersen `git tag v0.3.1 && git push origin v0.3.1` de olur.

## Testler

```bash
cd pc && pytest -q tests
```

## Sorun giderme

| Sorun | Çözüm |
|---|---|
| `doctor`: uygulamaya bağlanılamadı | Telefonda "Öğrenme modu" açık mı? `adb devices` telefonu görüyor mu? |
| Kayıtta swipe sayısı 0 | `python -m subway_rl view` ile swipe'ların algılandığını kontrol et. Bazı telefonlarda dokunmatik cihaz farklıdır; `adb shell getevent -lp` çıktısını kontrol et. |
| Ölümden sonra oyun yeniden başlamıyor | Reklam/açılır pencere çıkıyorsa telefonu uçak moduna al. Yeni bir ekran türü varsa `collect-states` ile OTHER olarak etiketle ve sağ tıkla dokunma noktası kaydet, sonra `train-states`. |
| Ajan swipe yapmıyor | Erişilebilirlik servisi kapanmış olabilir (bazı telefonlar pil tasarrufu için kapatır). Uygulamanın pil optimizasyonunu kapat. |
| Ajan iki şerit birden kayıyor | `--cooldown 4` ya da `export --cooldown 4` dene. |
| Ajan çok az swipe yapıyor | `play --min-conf 0.25` ile eşiği düşür; uygun değeri `export --min-conf` ile kaydet. |
| Swipe oyunda algılanmıyor / iki şerit kayıyor | `python -m subway_rl calibrate` ile uzunluğu/süreyi ayarla, sonra `export` + `deploy`. |
| `phone-stats` dosyayı alamıyor | Bazı Android 13+ telefonlarda `Android/data` klasörüne adb erişemez; dosya yolu: `Android/data/com.subwayrl.agent/files/episodes.csv`, telefondaki dosya yöneticisiyle de kopyalanabilir. |
| APK güncellenmiyor ("uygulama yüklenmedi") | 0.3.0 öncesi bir sürüm kuruluysa imza farklıdır: eskisini bir kez kaldırıp yeniden kur. |

## Notlar

- Proje araştırma ve eğitim amaçlıdır. Ajanı çevrimiçi skor tablolarında kullanma; oyunun kullanım koşullarına aykırı olabilir.
- Uygulama sadece `127.0.0.1` üzerinden (USB/adb) dinler. Wi-Fi seçeneğini sadece güvendiğin ağda aç.

## Klasör yapısı

```
android/        Telefon uygulaması (Kotlin): yakalama, swipe, köprü, telefonda ajan
pc/subway_rl/   PC tarafı (Python/PyTorch)
  device.py       telefon bağlantısı        touch.py     getevent -> swipe algılama
  sim.py          simülatör                 session.py   kayıt formatı
  states.py       durum sınıflandırıcısı    dataset.py   etiketleme kuralları
  models.py       sinir ağları              train_bc.py  taklit öğrenme
  agent.py        ajan karar kuralı         runner.py    kayıt/oynatma/DAgger döngüleri
  ppo.py          PPO ince ayarı            export.py    ONNX + telefona yükleme
docs/           mimari, protokol, tez planı
```

# Mimari

```
                ┌──────────────────── TELEFON (Android) ────────────────────┐
                │ Subway Surfers (değiştirilmemiş)                         │
                │      ▲ swipe/dokunma            │ ekran                  │
                │ GestureService            FrameGrabber (MediaProjection) │
                │ (Accessibility)           360xH yakala -> 96x160 RGB     │
                │      ▲                          │                        │
                │      ├──── AgentRunner ◄────────┤  (UYGULAMA MODU)       │
                │      │     policy.onnx + state.onnx, 20 Hz               │
                │      └──── BridgeServer ◄───────┘  (ÖĞRENME MODU)        │
                └────────────────│─────────────────────────────────────────┘
                     TCP 7777 (adb forward)   +   adb shell getevent (insan dokunuşları)
                ┌────────────────▼──────────────── PC ───────────────────────┐
                │ AppDevice ── record / play / dagger / ppo / deploy         │
                │ Session (diskte) ── dataset ── train_bc / states / ppo     │
                └────────────────────────────────────────────────────────────┘
```

## Temel tasarım kararları

### 1. Ön-işleme telefonda, iki modda da aynı kod
Gözlem karesi (96x160 RGB) **her zaman telefonda** `FrameGrabber.latestObs()` ile üretilir. Öğrenme modunda PC'ye bu baytlar gönderilir, uygulama modunda aynı baytlar ONNX modeline verilir. Böylece "eğitimde başka, uygulamada başka görüntü" hatası olamaz. Normalizasyon (`/127.5 - 1`) modelin içindedir.

### 2. İnsan swipe'ları `getevent` ile okunur
Kullanıcı oyunu telefonda doğal şekilde oynar. `adb shell getevent -lt` dokunmatik ekranın ham olaylarını verir (root gerekmez). `touch.SwipeDetector`, oyunun algıladığı gibi hareket eşiği (ekran genişliğinin %4.5'i) aşıldığı anda yönü belirler ve her dokunuşta tek swipe üretir. İki kısa dokunuş (<320 ms) HOVER (kaykay) olarak algılanır.

Saat eşleme: evdev zaman damgası bazı cihazlarda CLOCK_REALTIME, bazılarında CLOCK_MONOTONIC'tir. Her kare hem `System.nanoTime()` hem de `currentTimeMillis()` taşır; `ClockMapper` ilk olayda hangisinin olduğunu otomatik bulur.

### 3. Etiket kaydırma (label shift)
İnsan t anında swipe yaptıysa etiket `ts ≤ t − label_shift` olan son kareye konur. `label_shift` (varsayılan 80 ms) **ajanın kendi gecikmesidir** (yakalama, çıkarım ve jest süresi). Böylece ajanın swipe'ı oyuna insanınkiyle aynı anda ulaşır. Zıplama gibi zamanlaması kritik hareketler için bu önemlidir.

### 4. Çift swipe önleme: cooldown (ve neden eylem geçmişi KULLANILMIYOR)
Şerit değiştirme animasyonu ~200 ms sürer. Bu sırada ekran hâlâ "sola git" gibi görünür ve model ikinci kez swipe yapabilir (iki şerit kayar). Bunu karar kuralındaki **cooldown** önler: aynı eylem 3 adım içinde tekrarlanmaz. 4 karelik yığın da hareketin sürdüğünü gösterir.

İlk tasarımda modele son 8 eylem de veriliyordu. Simülatör deneyinde bu, taklit öğrenmenin bilinen **nedensel karışıklık (causal confusion)** sorununa yol açtı (de Haan ve ark., NeurIPS 2019). Uzman eylemleri art arda yaptığı için (eylem etiketli karelerin %91'inde son 8 adımda başka bir eylem vardı), model ekrana bakmak yerine "az önce bir şey yaptıysam yine yap" kısayolunu öğrendi:

| Değerlendirme | Olay-F1 |
|---|---|
| Doğrulama, gerçek geçmişle | 0.89 |
| Aynı model, geçmiş sıfırlanınca | 0.34 |
| Kapalı döngüde oynama | neredeyse hiç eylem yok, ilk engelde ölüm |

Bu yüzden `PolicyNet(use_history=False)` varsayılandır: geçmiş girdisi ONNX arayüzünde korunur (telefon kodu değişmez) ama model içinde sıfırlanır. Bu bulgu tezde "tasarım hatası ve düzeltmesi" olarak anlatılabilir (E4 ablation).

### 5. Sınıf dengesizliği ve kalibrasyon
Karelerin ~%90'ı NOOP'tur. Kayıp, `1/sqrt(frekans)` ağırlıklıdır. Bu ağırlıklandırma olasılıkları saptırır; eğitim sonunda `logit_bias = −log(w)` ile düzeltilir, böylece çıktılar kalibre olur. Karar kuralı: "NOOP dışındaki en olası eylemin olasılığı ≥ min_conf ise o eylemi yap". `min_conf`, doğrulama verisinde olay-F1'i en iyi yapan değer olarak otomatik seçilir.

### 6. Durum sınıflandırıcısı
Küçük bir CNN (≈85K parametre) 5 sınıfı ayırır. Gerçek zamanda tek karelik hataları önlemek için `StateTracker` değişikliği ancak 4 ardışık karede onaylar. Kullanım yerleri:
- Eğitim verisinden PLAYING dışındaki kareleri ayıklamak
- Ölümden önceki 0.5 sn'yi atmak (`death_trim_s`, insanın hatalı kararları)
- PPO'da bölüm sonu ve ödül
- Otomatik yeniden başlatma (`taps.json`)

### 7. Politika ağı
Girdi: son 4 kare `[4,160,96,3] uint8` ve geçmiş eylemler `[48]` (varsayılan olarak yok sayılır, bkz. 4).
Kodlayıcı: 5x5 stride 2 konvolüsyon ve 3 ResBlock (stride 2), çıkış `128×10×6`, ardından FC 256, sonra 256'lık gövde. Çıkışlar: politika (6) ve değer (1, PPO için). Yaklaşık 2.4M parametre; PC CPU'da ~5 ms, telefonda ONNX ile ~5-20 ms.

Veri artırma: parlaklık/kontrast, ±4 piksel kaydırma, yatay ayna (SOL↔SAĞ etiketleri ve geçmişte de değiştirilir).

### 8. DAgger
`dagger` komutunda ajan oynar, `getevent` insan swipe'larını izler. İnsan swipe'ı ajanı geçersiz kılar ve sonraki 0.5 sn ajan bekler (handover). Etiketleme:
- İnsan swipe'ları: etiket
- İnsan müdahalesinden önceki 0.6 sn'deki ajan eylemleri: yanlış kabul edilip atılır
- Müdahale edilmeyen ajan eylemleri: doğru kabul edilir

### 9. PPO
- BC'den başlar, referans politika = BC (dondurulmuş). Kayıp: `clip-PPO + 0.5·değer + β·KL(π‖π_BC) − 0.002·entropi`
- İlk iterasyon sadece değer başını ısıtır (politika değişmez)
- BatchNorm istatistikleri sabit tutulur (küçük RL partileri bozmasın)
- Ödül: adım başına +0.1, ölüm −5, swipe başına −0.005. Ölüm algılama gecikmesi (4 adım) kadar son adımlar atılır.
- Güncellemeler bölümler arasında yapılır; o sırada oyun skor ekranında bekler.

## Zamanlama
Kontrol frekansı 20 Hz'dir. Telefon kareleri sabit hızda gönderir; PC her kareye bir karar verir. Uygulama modunda döngü telefonda 20 Hz'de çalışır.

## Simülatör doğrulaması (kapalı döngü hata analizi)

Çevrimdışı olay-F1 yüksek (~0.84) olduğu hâlde ajanın simülatörde ortalama ~5 sn yaşaması, sorunun
eğitimde değil **gösterim verisinde** olduğunu gösterdi. Ajan simülatörde adım adım oynatılıp her adımda
uzmanın (`sim.expert(1.0)`) önerisiyle karşılaştırıldığında (kapalı döngü teşhisi) ajanın tehlike anında
**hiç eylem yapmadığı** görüldü. Aynı model uzmanın kendi yörüngesinde ise eylemleri iyi tahmin ediyordu.

Neden: eski simülatör uzmanı tehlike anında her tık YUKARI/AŞAĞI/SOL/SAĞ arasında gidip geliyordu
(eylemlerin ~%30'u art arda zıt eylemdi; yuvarlanma zıplamayı iptal ettiği için yine de hayatta
kalıyordu). Etiketlerin çoğu bu titreme zincirlerinin içindeydi; model "yuvarlanıyorsam zıpla,
havadaysam yuvarlan" örüntüsünü öğrendi, zincirin **ilk** eylemini (tehlikeye ilk tepki) öğrenemedi.
Kapalı döngüde zincir hiç başlamadığı için ajan hiçbir şey yapmadı. Bu, taklit öğrenmede "gösterim
kalitesinin" önemini gösteren bir bulgudur; gerçek insan verisinde de tutarsız/gereksiz swipe'lar
benzer etki yapar.

Düzeltilmiş uzman (`sim.py`):
1. Hiçbir şey yapmamak güvenliyse NOOP.
2. Eylem **gerekli** olmalı: aynı plan o eylem yerine NOOP ile de kurtarıyorsa sayılmaz.
3. Gerekli eylem `MARGIN` tık (şerit: 8, zıplama/yuvarlanma: 3) veya daha sonra yapılabiliyorsa
   beklenir; böylece eylem "son mümkün andan" bir pay önce yapılır ve öğrenen ajana zamanlama
   toleransı kalır.
4. Plan ufku eyleme göre sabittir (kayan ufuk, uzmanın "sonra yaparım" deyip sonra hiçbir şey
   yapamamasına yol açıyordu).

Sonuçlar (2 çekirdekli CPU, 16×12000 kare uzman verisi = ~2.7 sa oyun, 7 dönem × 400 adım BC;
değerlendirme: 30 bölüm, seed 2024, deterministik karar kuralı):

| Politika | Ort. süre (sn) | Medyan | Maks |
|---|---|---|---|
| Eski uzmanın verisiyle BC (önceki gece) | ~5.5 | – | – |
| BC (düzeltilmiş uzman) | 33.9 ± 31.5 | 28.7 | 140.7 |
| BC + DAgger 1 tur | 29.5 ± 24.6 | 25.2 | 127.8 |
| BC + DAgger 2 tur | 25.5 ± 15.0 | 25.0 | 54.9 |
| + PPO (3 güncelleme, T=0.5, lr 2e-5) | 32.1 ± 28.7 | 24.1 | 125.4 |
| Uzman (skill 0.99, aynı seed, 10 bölüm) | 67.4 | – | 119.4 |

Ek bulgular:
- Karar eşiği: `min_conf` 0.2 / 0.35 / 0.5 → 14.6 / 14.1 / 7.1 sn (seed 999). Yüksek eşik eylemleri
  kaçırtıyor; doğrulamada seçilen düşük eşik doğru.
- Zamanlama (açık döngü, uzman yörüngesi): doğru tetiklenen eylemlerin çoğu uzmanla aynı karede veya
  1 kare önce (ort. −0.6 kare). Hataların ana kaynağı zamanlama değil, ~%18 **yanlış eylem türü**
  (ör. SAĞ yerine SOL) ve çift şerit değişimi gibi seyrek durumlar.
- DAgger (müdahaleli) bu bütçede anlamlı iyileşme getirmedi (farklar standart hata ~5 sn içinde).
  Olası neden: müdahale edilmeyen ajan eylemleri doğru kabul edildiği için ajanın erken ama zararsız
  eylemleri pozitif etiket oluyor ve zamanlamayı kaydırıyor. Gerçek telefonda DAgger'ı değerlendirirken
  bu etki ölçülmeli (`LabelCfg(use_agent_events=False)` ile karşılaştırma önerilir).
- PPO yalnızca 3 güncelleme (CPU süresi) çalıştı: 25.5 → 32.1 sn, istatistiksel olarak anlamlı değil.
- PPO: dağıtılan kural deterministik (eşik + cooldown), PPO ise olasılıksal politikayı eğitir.
  T=1 örneklemede kalibre BC olasılıkları saniyede ~1 rastgele swipe üretir (oyunda ölümcül); bu yüzden
  varsayılan örnekleme sıcaklığı T=0.5 yapıldı ve log-olasılık/KL aynı sıcaklıkla hesaplanır.

## Simülatör doğrulaması 2: neler işe yarıyor, neler yaramıyor (10 Aralık)

Önceki tablo 30 bölümlük değerlendirmelere dayanıyordu ve bu ölçümlerin gürültüsünün çok yüksek olduğu
görüldü (std ≈ 30 sn: aynı model iki 30 bölümlük ölçümde 23 ve 37 sn verebiliyor). Bu bölümdeki tüm
sayılar **100 bölüm, yeni oyun dizisi (seed 7000)** ile ölçüldü; p değerleri tek yönlü Mann-Whitney U.

Kurulum: 16 × 12000 kare uzman gösterimi (~2.7 sa oyun, uzman skill 0.99), BC 24 epoch × 400 adım
(batch 128), 2 çekirdekli CPU. İnce ayarların hepsi aynı: BC'den başla, lr 3e-4, 2-4 epoch × 300 adım.

| Model | Ort. (sn) | Medyan | >60 sn | p (kontrolden iyi) |
|---|---|---|---|---|
| BC, 12 epoch | 27.2 ± 3.0 | 17.2 | %12 | – |
| BC, en iyi (24 epoch içinden) | 28.0 ± 2.4 | 21.7 | %14 | – |
| **Kontrol:** BC + aynı ince ayar, ek yöntem yok | 32.7 ± 3.1 | 24.6 | %16 | – |
| + zaman dengesi (`--time-balance 0.7`) | 32.6 ± 3.1 | 25.3 | %14 | 0.42 |
| + 6 oturum temiz ek veri | 30.8 ± 3.0 | 24.6 | – | – |
| + 6 oturum DART bozuculu ek veri (`--disturb 3`) | 29.3 ± 3.3 | 19.0 | – | – |
| + DAgger 1 tur, `all` etiketleme | 30.0 ± 3.3 | 20.4 | %11 | 0.77 |
| + DAgger 1 tur, `windows` (HG-DAgger) | **39.2 ± 4.5** | 25.9 | **%22** | 0.39 |
| + DAgger 2 / 3 / 4 tur (`windows`) | 29.1 / 27.4 / 29.0 | 20-24 | %11-13 | >0.7 |
| Kontrol + ayna TTA (çıkarımda) | 36.7 ± 3.8 | 26.7 | %19 | 0.30 |
| Kontrol + PPO 25 iterasyon (~60 bin adım), son | 32.5 ± 3.5 | 18.1 | – | – |
| Kontrol + PPO, eğitimde en iyi iterasyon | 29.7 ± 3.1 | 18.9 | – | – |
| Kontrol, olasılıksal karar (p^(1/0.5)'ten örnekleme) | 38.9 ± 3.5 | 31.5 | – | 0.10* |
| Kontrol + PPO, olasılıksal karar | 33.2 ± 3.3 | 21.1 | – | – |
| Kontrol, eşik/cooldown taraması (0.12-0.3 / 1-3) | 30.1-36.3 | 21.8-24.1 | – | >0.2 |
| Uzman (30 bölüm) | 104.4 | – | – | – |

\* olasılıksal ve deterministik karar kuralı karşılaştırması (aynı model).

**Dürüst sonuç:** bu veri ve hesaplama ölçeğinde simülatörde hiçbir yöntem, aynı ince ayarı yapan kontrole
göre istatistiksel olarak anlamlı bir iyileşme göstermedi. Ajan uzmanın ~%30'u kadar hayatta kalıyor.

Ayrıntılı teşhisler:

1. **Daha uzun eğitim tavanı aşmıyor.** 12. epoch'tan sonra kapalı döngü performansı değişmiyor
   (doğrulama olay-F1 0.85 → 0.92 yükselirken). Ek %37 veri de değiştirmiyor.
2. **Uzmanın yörüngesinde ajan iyi.** Uzman oynarken ajanın "ne yapardım" kararları uzmanın eylemlerinin
   %88'ini ±12 kare içinde yakalıyor, zaman farkı ortalama −0.5 kare; düşük ve yüksek hızda aynı.
   Yani hız algısı sorun değil. Kaçırılan eylemlerin çoğunda doğru eylemin olasılığı ~0.02 (durum hiç
   tanınmıyor), bir kısmı eşiğin hemen altında (0.17-0.19). SOL/SAĞ kararsızlığı (ayna artırmasından
   şüphelenilmişti) ölçüldü, nedeni değil.
3. **Kapalı döngüde hata birikiyor** (dağılım kayması): %12 kaçırma ≈ her ~15 sn'de bir hata; bir hatadan
   sonra ajan uzmanın hiç görmediği durumlara düşüyor.
4. **Simülatör oyunun başında gerçek oyundan sert.** Düşük hızda (2.4 px/kare) yüksek bariyerin altından
   yuvarlanmanın işe yaradığı pencere sadece ~3 kare; ajan 2 kare erken yuvarlandığında ölüyor
   (ölümlerin tekrar eden tipi). Nedeni simülatördeki karakterin koşu yönündeki çarpışma kutusunun
   uzunluğu (14 px). Gerçek oyunda karakter bu yönde ince olduğu için pencere daha geniş. Genel olarak
   zıplama/yuvarlanma penceresi ~6 kare, şerit değiştirme ~9-10 kare (ölçüldü).
5. **Uzman gözlemlenebilirliği** kontrol edildi: uzman planlarken gelecekteki (henüz ekranda olmayan)
   engelleri bilebiliyordu; ölçümde bu 152 kararın hiçbirini değiştirmedi, yine de kapatıldı.
6. **PPO** (BC'den, KL cezası 0.2, lr 2e-5, T=0.5): ilk politika güncellemesi ajanı çökertti
   (eğitim bölümleri 37.5 → 4.5 sn), sonra toparlandı; eğitim sırasındaki bölüm ortalamaları
   iterasyon başına birkaç bölüm olduğu için çok gürültülü (24-88 sn). 100 bölümlük değerlendirmede
   ne deterministik ne olasılıksal kuralla kontrolü geçti. Bu bütçe (2 çekirdek CPU, ~60 bin adım)
   RL için çok küçük; GPU ile ve değer ağının daha uzun ısınmasıyla tekrar denenmeli.
7. **Karar kuralı**: deterministik eşik/cooldown değerleri geniş bir aralıkta önemsiz. Olasılıksal
   örnekleme sınırda daha iyi (p=0.10); gerçek telefonda `play` ile karşılaştırılmaya değer.
8. **DAgger `windows` > `all`** her iki değerlendirmede de (30 ve 100 bölüm) gözlendi ve HG-DAgger
   literatürüyle uyumlu, bu yüzden varsayılan `windows`. Ancak ek turlar iyileştirmedi. Olası neden:
   her tur yeni bir OneCycle ince ayarıdır (öğrenme oranı yeniden ısınır) ve tur başına eklenen veri
   (~2-3 bin kare) 163 bin gösterim karesi yanında küçüktür. Müdahale sıklığı turlar boyunca ~7/dk'da
   sabit kaldı; bu, DAgger'ın işe yaradığını gösteren asıl metrik olarak gerçek telefonda izlenmeli.

**Gerçek telefon için çıkarımlar:**
- Değerlendirmede en az 50-100 bölüm kullanın; 10-30 bölümle yöntemleri karşılaştırmak yanıltıcıdır.
- Bir yöntemi her zaman **aynı ince ayarı yapan kontrol** ile karşılaştırın (ek eğitimin kendisi +5 sn getirdi).
- Gerçek insan verisi simülatör uzmanından farklıdır: insan daha sık ölür (oyun başı daha çok temsil edilir),
  planlaması daha basittir (taklit etmesi daha kolay olabilir) ve gerçek oyun zamanlama açısından daha
  affedicidir. Simülatör sonuçları gerçek oyun için kötümser bir alt sınır olarak okunmalı.
- DAgger'da müdahale sıklığını (dakika başına) her turdan sonra raporlayın; düşmüyorsa daha fazla tur
  yerine daha fazla gösterim verisi toplayın.

## Simülatör doğrulaması 3: GPU ölçeği (11 Aralık, Google Colab T4)

Soru: CPU'daki ~30-39 sn tavanı yöntemden mi, hesaplama miktarından mı kaynaklanıyor?
Betik: `pc/scripts/gpu_experiment.py`, notebook: `notebooks/gpu_experiment.ipynb`. Aynı simülatör, aynı
16 × 12000 kare uzman verisi (aynı seed'ler), aynı 100 bölümlük değerlendirme (seed 7000). Tek fark:
BC her epoch'ta verinin tamamından geçer (24 epoch × 1275 adım ≈ 30 bin adım; CPU'da 9.6 bin adım).

| Model (100 bölüm) | Ort. (sn) | Medyan | >60 sn | p (CPU kontrolüne göre) |
|---|---|---|---|---|
| CPU kontrol (BC + ince ayar, önceki en iyi) | 32.7 ± 3.1 | 24.6 | %16 | – |
| GPU BC w32, tam epoch | 41.8 ± 3.6 | 31.2 | %21 | **0.019** |
| GPU BC w32 + ince ayar | **51.3 ± 4.1** | **40.6** | **%32** | **<0.001** |
| GPU BC w64 (4× hesaplama), tam epoch | 42.6 | 31.0 | – | – |
| GPU BC w64 + ince ayar | 46.4 | 31.3 | – | – |
| GPU w32 + ince ayar + DAgger 1 tur (30 bölüm müdahale) | 43.1 | 33.2 | – | – |
| Uzman | 104.4 | – | – | – |

GPU BC w32 + ince ayar, GPU BC w32'den de anlamlı olarak iyi (p = 0.047).

**Sonuç:** Tavan yöntemden değil **eğitim miktarından** kaynaklanıyordu. CPU'daki "12. epoch'tan sonra
iyileşme yok" gözlemi yalnızca o dar bütçe aralığı için geçerliydi; eğitim ~3 kat artırılınca ajan
anlamlı şekilde iyileşti (uzmanın ~%50'si). Model boyutu (w32 → w64) ek fayda getirmedi; darboğaz
model kapasitesi değil. Doğrulama olay-F1: CPU 0.92 → GPU 0.947.

DAgger (GPU tabanı üzerinde): müdahale sıklığı turdan tura düştü (dakikada 5.63 → 4.35, ajan insana daha az
ihtiyaç duyuyor), ancak 1. tur sonrası kapalı döngü süresi tabandan düşük çıktı (43.1 ve 51.3 sn).
Pro hesabın Colab GPU kotası 2. tur sırasında doldu ve makine kapandı; kalan turlar ve uzun PPO ikinci
hesapta yeniden çalıştırıldı (aşağıda).

### Eğitim çalıştırmaları arası varyans

İkinci hesapta aynı veri, aynı seed'ler ve aynı ayarlarla yeniden eğitilen "GPU BC w32 + ince ayar" modeli
**43.1 ± 3.8 sn** (medyan 32.6, >60 sn %21) verdi; ilk çalıştırma 51.3 sn idi. GPU'daki deterministik olmayan
işlemler yüzünden **aynı tarifin iki eğitimi arasında ~8 sn fark** olabiliyor. Sonuç: tek bir eğitim
çalıştırmasıyla iki yöntemi karşılaştırmak yetmez; tez için her koşulda en az 2-3 eğitim tekrarı önerilir.
Her iki çalıştırma da CPU kontrolünden (32.7 sn) belirgin şekilde iyi.

### PPO (düzeltilmiş) — gerçek RL ince ayarı

Bu deney sırasında PPO'daki asıl hata bulundu: değer başlığının kaybı paylaşılan gövdeye akıyor ve değer
ısınması önceden eğitilmiş politikayı bozuyordu (ilk iterasyonda bölüm süresi 28 → 4 sn, KL 0.17). CPU'daki
tüm PPO çöküşlerinin nedeni buydu. Düzeltme: PPO'da değer başlığı ayrılmış (detach) özelliklerle çalışır
(`PolicyNet.ppo_forward`); düzeltmeden sonra ilk güncelleme KL'si 0.0001.

Düzeltilmiş PPO, taban modelden (43.1 sn) başlatıldı: lr 3e-5, KL cezası 0.2, T = 0.5, 4096 adım/iterasyon.

| PPO iterasyonu (10'luk ortalama, eğitimdeki olasılıksal politika) | 0-9 | 10-19 | 20-29 | 30-39 | 40-48 |
|---|---|---|---|---|---|
| Bölüm süresi (sn) | 47.6 | 51.0 | 55.5 | 54.6 | 34.6 |
| KL(π ‖ π_BC) | 0.0008 | 0.0024 | 0.0043 | 0.0102 | 0.0171 |

KL ~0.01'i geçince performans düştü; eğitim 49. iterasyonda (~200 bin adım) durduruldu.

| Model (100 bölüm, deterministik karar kuralı) | Ort. (sn) | Medyan | >60 sn | p (tabandan iyi) |
|---|---|---|---|---|
| Taban: GPU BC w32 + ince ayar (2. çalıştırma) | 43.1 ± 3.8 | 32.6 | %21 | – |
| + PPO, 49. iterasyon (son) | **48.5 ± 4.1** | **39.6** | **%27** | 0.156 |
| + PPO, eğitimde en iyi görünen iterasyon | 45.9 ± 4.2 | 33.1 | %22 | 0.390 |

Düzeltilmiş PPO ilk kez ajanı bozmadan iyileştirme yönünde ilerledi (+5.4 sn ortalama, +7 sn medyan),
ancak bu bütçede istatistiksel olarak anlamlı değil. Öneri: KL'yi 0.005 civarında tutan uyarlanabilir
KL katsayısı veya daha düşük lr ile daha uzun eğitim, ve "eğitimde en iyi" yerine son checkpoint
(eğitim içi bölüm ortalamaları çok gürültülü; en iyi seçimi yanıltıcı oldu).

**Gerçek telefon için çıkarım:** GPU'lu bir bilgisayarda `train-bc` her epoch'ta tüm veriden geçsin
(`--max-steps` vermeyin), ardından düşük öğrenme oranlı ince ayar yapın:
`train-bc --init workspace/models/policy_bc.pt --lr 3e-4 --epochs 3 --out workspace/models/policy_ft.pt`.
Simülatörde bu iki adım birlikte en büyük kazancı verdi.

### DAgger (GPU tabanı üzerinde, 5 tur)

Taban: 2. çalıştırmanın BC w32 + ince ayar modeli (43.1 sn). Her tur: 30 bölüm müdahaleli oyun
(HG-DAgger `windows`), birikimli veriyle 2 × 600 adım ince ayar (lr 1e-4, ısınmasız), 100 bölüm değerlendirme.

| Tur | Müdahale / dk | Müdahaleli oyun (sn) | Ajan tek başına, 100 bölüm (sn) | Medyan |
|---|---|---|---|---|
| taban | – | – | 43.1 | 32.6 |
| 1 | 5.67 | 83.6 | 44.4 | 33.5 |
| 2 | 5.20 | 60.0 | 42.0 | 33.3 |
| 3 | 4.13 | 58.6 | 40.8 | 31.3 |
| 4 | 3.97 | 51.4 | 43.7 | 31.2 |
| 5 | 3.75 | 67.1 | (kota doldu) | – |

**Bulgu:** müdahale sıklığı her turda düştü (5.67 → 3.75/dk, −%34): ajan, insanın müdahale ettiği
durumlarda giderek insana benziyor. Ancak ajanın **tek başına** hayatta kalma süresi değişmedi
(40.8-44.4 sn, hepsi tabanın ±3 sn'si içinde). Olası açıklamalar: (1) müdahaleler sadece "uzmanın
fark ettiği" hataları düzeltiyor; ajanı öldüren hataların bir kısmı uzmanın da kurtaramadığı, daha
önceki kararlardan kaynaklanan durumlar (müdahaleli oyunda bile ölüm var); (2) tur başına eklenen veri
(~30 bölüm) 163 bin gösterim karesi yanında küçük; (3) müdahale sıklığı, ajan daha erken öldüğü için
de düşebilir (müdahaleli oyun süresi 83.6 → 51.4 sn azaldı). Tez için önemli bir sonuç: **DAgger'da
müdahale sıklığının düşmesi, tek başına performans arttığı anlamına gelmez**; ikisi ayrı ölçülmeli.

### GPU deneyinin özeti

| Yöntem | Etki (100 bölüm) | Anlamlı mı? |
|---|---|---|
| Daha fazla BC eğitimi (CPU 9.6 bin → GPU 30 bin adım) | 28.0 → 41.8 sn | evet (p = 0.019) |
| Düşük lr ince ayar | +4 ile +9 sn (iki çalıştırma) | 1. çalıştırmada evet (p = 0.047) |
| Daha büyük model (w64) | fark yok | hayır |
| PPO (düzeltilmiş) | 43.1 → 48.5 sn | hayır (p = 0.16), ama artık bozmuyor |
| DAgger (5 tur) | fark yok; müdahale sıklığı −%34 | hayır |
| Eğitim tekrarları arası fark | ~8 sn | – |

En iyi gözlenen model: GPU BC w32 + ince ayar, 51.3 sn (medyan 40.6, %32'si 60 sn'yi geçiyor);
uzmanın ~%50'si. CPU'daki başlangıç noktası 28.0 sn idi.

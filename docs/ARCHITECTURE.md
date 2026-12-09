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

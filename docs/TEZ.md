# Tez planı ve deney tasarımı

## Önerilen başlık
**"Gerçek Bir Mobil Oyunda Görüntüden Öğrenen Ajan: Taklit Öğrenme, İnsan Müdahalesi (DAgger) ve PPO ile Subway Surfers"**

## Araştırma soruları
1. Sadece taklit öğrenme (BC) ile insan seviyesine ne kadar yaklaşılabilir?
2. İnsan müdahalesi (DAgger) bir saatlik ek veriyle, aynı süre daha fazla BC verisi toplamaktan daha mı etkilidir?
3. Gerçek oyunda (hızlandırılamayan ortam) PPO ince ayarı BC politikasını iyileştirir mi? KL cezası kararlılığa ne katkı sağlar?
4. Tasarım kararlarının etkisi (ablation): eylem geçmişi girdisi, etiket kaydırma, kare yığını, veri artırma.

## Simülatörde şu ana kadar bulunanlar (ayrıntı: ARCHITECTURE.md, doğrulama 2 ve 3)
- **Soru 1 (BC):** Tavanı belirleyen eğitim miktarı. CPU'da 28 sn, GPU'da 3 kat eğitimle 42 sn (p=0.019), ince ayarla 43-51 sn; uzman 104 sn. Model boyutu etkisiz.
- **Soru 2 (DAgger):** Müdahale sıklığı 5 turda %34 düştü, ama ajanın tek başına performansı değişmedi. "Müdahale azaldı" ile "ajan iyileşti" ayrı ölçülmeli.
- **Soru 3 (PPO):** Değer başlığının gradyanı BC politikasını bozuyordu; düzeltildi. Düzeltilmiş PPO 43.1'den 48.5 sn'ye çıkardı (p=0.16). KL ~0.01'i geçince performans düşüyor.
- **Metodoloji:** 30 bölümlük ölçümler yanıltıcı (std ≈ ortalama); aynı tarifin iki eğitimi arasında ~8 sn fark var. 100 bölüm, kontrol grubu ve eğitim tekrarları şart.

## Deneyler (her biri en az `play --episodes 50` ile değerlendirilir)

| # | Deney | Karşılaştırma |
|---|---|---|
| E1 | Veri miktarı | 30 dk / 1 sa / 2 sa / 4 sa insan verisiyle BC |
| E2 | DAgger | BC (N saat) ve BC + DAgger (N−1 sa + 1 sa müdahale); DAgger etiketleme: `--dagger-mode all` ve `windows` (HG-DAgger) |
| E3 | PPO | DAgger politikası, ardından PPO (KL β = 0 / 0.2 / 1.0) |
| E4 | Ablation | eylem geçmişi girdisi (nedensel karışıklık, `use_history=True`) · label_shift = 0 · STACK = 1 · ayna artırma yok |
| E5 | Telefonda çalışma | PC'den oynatma (`play`) ve telefonda bağımsız çalışma (uygulama modu) karşılaştırması: bölüm süresi, çıkarım süresi, karar gecikmesi. Veri: `doctor` (kare gecikmesi), `phone-stats` (telefondaki `episodes.csv`) |
| E6 | İnsan referansı | Senin 30 oyunluk ortalama süren |

Metrikler: bölüm süresi (ortalama, medyan, maksimum), olay-F1, swipe/sn, telefonda çıkarım süresi (ms).

İstatistik: her koşul için en az 30 bölüm; ortalama ± standart sapma; Mann-Whitney U testi.

Simülatör (`sim-pipeline`), yöntemin kontrollü ortamda doğrulanması için ayrı bir bölüm olarak kullanılabilir (uzman oyuncuya karşı, tekrar edilebilir). İlk sonuçlar ve "gösterim kalitesi" bulgusu (titreyen uzman → ajan hiç eylem yapmıyor) için bkz. `ARCHITECTURE.md` → *Simülatör doğrulaması*. Bu bulgu E4'e "gösterim tutarlılığı" ablation'ı olarak eklenebilir.

## Bölüm taslağı
1. Giriş: oyun yapay zekâsı, gerçek ortamda öğrenmenin zorlukları
2. Literatür: DQN/Atari, BC, DAgger (Ross 2011), PPO (Schulman 2017), VPT (Baker 2022), sim-to-real
3. Sistem tasarımı: Android yakalama ve jest, protokol, gecikme analizi
4. Yöntem: veri toplama, etiketleme, ağ mimarisi, DAgger, PPO+KL
5. Deneyler ve sonuçlar (E1-E6)
6. Tartışma: sınırlılıklar (oyun güncellemeleri, cihaz bağımlılığı), etik
7. Sonuç ve gelecek çalışmalar

## Savunmada gösterilecekler
- Canlı demo: telefonda "AI" düğmesi (uygulama modu)
- Eğitim öncesi ve sonrası video karşılaştırması
- Öğrenme eğrileri (`report`), ablation tablosu
- Kısa video: DAgger müdahalesinin nasıl çalıştığı

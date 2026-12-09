# PC ↔ Telefon protokolü (v1)

TCP, port 7777. Telefon sunucudur (varsayılan sadece 127.0.0.1; PC `adb forward tcp:7777 tcp:7777` ile bağlanır).

Her mesaj şu biçimdedir: `tip (1 bayt) | uzunluk (uint32, big-endian) | yük`

## Telefon → PC

| Tip | Yük |
|---|---|
| `I` INFO | JSON: `screen_w, screen_h, obs_w, obs_h, protocol, gesture_service, models` (bağlanınca bir kez) |
| `F` FRAME | `mono_ns:int64, wall_ms:int64, idx:int32, w:uint16, h:uint16, RGB baytları (h·w·3)`. `mono_ns` karenin **yakalanma** anıdır (`Image.timestamp`, System.nanoTime tabanı; makul değilse gönderim anı), `wall_ms` aynı ana karşılık gelen duvar saatidir |
| `K` ACK | Yüklenen dosyanın adı (ya da `ping`) |
| `L` LOG | UTF-8 metin |

## PC → Telefon

| Tip | Yük |
|---|---|
| `A` ACTION | `uint8` eylem: 0 NOOP, 1 LEFT, 2 RIGHT, 3 UP, 4 DOWN, 5 HOVER (çift dokunma) |
| `T` TAP | `float32 x, float32 y` (0..1, ekran oranı) |
| `C` CONFIG | JSON: `fps`, `swipe_cx`, `swipe_cy`, `swipe_dx`, `swipe_dy`, `swipe_ms` |
| `M` MODEL | `uint16 ad_uzunluğu, ad, dosya baytları` → `files/models/<ad>`; telefon `K` ile onaylar |
| `P` PING | boş |

## Model dosyaları (Uygulama modu)

- `policy.onnx`: girdiler `frames uint8[1,4,160,96,3]` ve `history float32[1,48]`; çıktılar `probs[1,6]` ve `value[1]`
- `state.onnx`: girdi `frame uint8[1,160,96,3]`; çıktı `probs[1,5]`
- `meta.json`: `min_conf`, `cooldown_steps`, `control_hz`, `state_confirm`, `taps`, ...

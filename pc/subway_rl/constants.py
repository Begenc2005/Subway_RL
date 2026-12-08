"""Telefon uygulaması ile PC arasında PAYLAŞILAN sabitler.

Bu değerler Android tarafındaki `Constants.kt` ile birebir aynı olmalıdır.
Gözlem ön-işleme (yeniden boyutlandırma) her iki modda da TELEFONDA yapılır,
böylece eğitimde görülen kare ile uygulamada görülen kare bayt bayt aynıdır.
"""

OBS_W = 96          # gözlem genişliği (piksel)
OBS_H = 160         # gözlem yüksekliği (piksel) - oyun dikey
OBS_C = 3           # RGB
FRAME_BYTES = OBS_W * OBS_H * OBS_C

STACK = 4           # politikaya verilen ardışık kare sayısı
HIST = 8            # politikaya verilen geçmiş eylem sayısı
CONTROL_HZ = 20     # karar frekansı (kare/saniye)

ACTIONS = ["NOOP", "LEFT", "RIGHT", "UP", "DOWN", "HOVER"]
N_ACTIONS = len(ACTIONS)
NOOP, LEFT, RIGHT, UP, DOWN, HOVER = range(N_ACTIONS)

# Oyun durumu sınıflandırıcısının sınıfları
STATES = ["PLAYING", "SAVE_ME", "GAME_OVER", "MENU", "OTHER"]
N_STATES = len(STATES)
PLAYING, SAVE_ME, GAME_OVER, MENU, OTHER = range(N_STATES)

DEFAULT_PORT = 7777
PROTOCOL_VERSION = 1

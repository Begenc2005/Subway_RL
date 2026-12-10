"""Mini 'Subway' simülatörü.

Amaç: tüm boru hattını (kayıt -> eğitim -> ajan -> RL -> değerlendirme)
telefon olmadan uçtan uca test etmek. Gerçek oyunla AYNI arayüzü (Device),
AYNI gözlem boyutunu (96x160 RGB) ve AYNI eylem setini kullanır.

Simülatör adım adım (lockstep) çalışır: next_frame() oyunu bir tık ilerletir.
"""
from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np

from . import protocol as P
from .constants import (CONTROL_HZ, DOWN, GAME_OVER, HOVER, LEFT, MENU, NOOP, OBS_H, OBS_W,
                        PLAYING, RIGHT, SAVE_ME, UP)
from .device import Device

LANES_X = [22, 48, 74]
PLAYER_Y0, PLAYER_Y1 = 122, 136
TRAIN, LOW, HIGH = 0, 1, 2
OB_H = {TRAIN: 46, LOW: 6, HIGH: 8}
OB_COL = {TRAIN: (200, 40, 40), LOW: (235, 200, 40), HIGH: (40, 90, 225)}
ACT_TICKS = 12  # zıplama / yuvarlanma süresi
TICK_NS = 1_000_000_000 // CONTROL_HZ


@dataclass
class Obstacle:
    lane: int
    kind: int
    y: float  # alt kenar


class SubwaySim:
    def __init__(self, seed: int = 0):
        self.rng = random.Random(seed)
        self.erng = random.Random(seed + 10_000)
        self.tick = 0
        self.state = MENU
        self.state_t = 0
        self.runs = 0
        self.last_run_ticks = 0
        self._new_run()
        self.state = MENU

    # ------------------------------------------------------------------ oyun
    def _new_run(self):
        self.lane = 1
        self.px = float(LANES_X[1])
        self.air = 0
        self.roll = 0
        self.speed = 2.2
        self.obs: list[Obstacle] = []
        self.next_spawn = 25.0
        self.run_ticks = 0
        self.hover = 0
        self.hover_left = 3

    def apply(self, a: int):
        if self.state != PLAYING:
            return
        if a == LEFT and self.lane > 0:
            self.lane -= 1
        elif a == RIGHT and self.lane < 2:
            self.lane += 1
        elif a == UP and self.air == 0:
            self.air, self.roll = ACT_TICKS, 0
        elif a == DOWN:
            self.roll, self.air = ACT_TICKS, 0
        elif a == HOVER and self.hover == 0 and self.hover_left > 0:
            self.hover, self.hover_left = 60, self.hover_left - 1

    def tap(self, x: float, y: float):
        if self.state == SAVE_ME and y > 0.8:
            self._goto(GAME_OVER)
        elif self.state == GAME_OVER and 0.25 < x < 0.75 and 0.78 < y < 0.92:
            self._goto(MENU)
        elif self.state == MENU:
            self._new_run()
            self.runs += 1
            self._goto(PLAYING)

    def _goto(self, s):
        self.state, self.state_t = s, 0

    def _spawn(self):
        # en az bir şeritte tren olmasın -> her zaman çözülebilir
        n = self.rng.choice([1, 1, 2, 2, 3])
        lanes = self.rng.sample([0, 1, 2], n)
        trains = 0
        for ln in lanes:
            k = self.rng.choice([TRAIN, TRAIN, LOW, HIGH])
            if k == TRAIN:
                trains += 1
                if trains == 3 or (n == 3 and trains == 2 and ln == lanes[-1]):
                    k = self.rng.choice([LOW, HIGH])
            self.obs.append(Obstacle(ln, k, -2.0))
        gap = self.rng.uniform(60, 95)
        self.next_spawn = gap

    def step(self):
        self.tick += 1
        self.state_t += 1
        if self.state == PLAYING:
            self.run_ticks += 1
            self.speed = min(5.0, 2.2 + self.run_ticks * 0.0025)
            tx = LANES_X[self.lane]
            self.px += float(np.clip(tx - self.px, -9.5, 9.5))
            self.air = max(0, self.air - 1)
            self.roll = max(0, self.roll - 1)
            self.hover = max(0, self.hover - 1)
            for o in self.obs:
                o.y += self.speed
            self.obs = [o for o in self.obs if o.y - OB_H[o.kind] < OBS_H + 5]
            self.next_spawn -= self.speed
            if self.next_spawn <= 0:
                self._spawn()
            if self._collide():
                if self.hover:
                    self.hover = 0
                    self.obs = [o for o in self.obs if not self._hits(o)]
                else:
                    self.last_run_ticks = self.run_ticks
                    self._goto(SAVE_ME)
        elif self.state == SAVE_ME and self.state_t > 40:
            self._goto(GAME_OVER)

    def _cur_lane(self) -> int:
        return int(np.argmin([abs(self.px - x) for x in LANES_X]))

    def _hits(self, o: Obstacle) -> bool:
        top, bot = o.y - OB_H[o.kind], o.y
        if bot < PLAYER_Y0 or top > PLAYER_Y1:
            return False
        if abs(LANES_X[o.lane] - self.px) > 13:
            return False
        if o.kind == LOW and self.air > 0:
            return False
        if o.kind == HIGH and self.roll > 0:
            return False
        return True

    def _collide(self) -> bool:
        return any(self._hits(o) for o in self.obs)

    # --------------------------------------------------------------- uzman
    def clone(self) -> "SubwaySim":
        c = SubwaySim.__new__(SubwaySim)
        c.__dict__.update(self.__dict__)
        c.obs = [Obstacle(o.lane, o.kind, o.y) for o in self.obs]
        c.rng = random.Random()
        c.rng.setstate(self.rng.getstate())
        # Uzman insan gibi sadece EKRANDAKİ engellerle planlar: planlama sırasında yeni engel doğmaz.
        # (Ölçüldü: ufuk içinde doğan engeller oyuncuya ulaşamadığı için kararlar değişmiyor, 0/152.)
        c.next_spawn = 1e9
        return c

    def effective(self, a: int) -> bool:
        if a == LEFT:
            return self.lane > 0
        if a == RIGHT:
            return self.lane < 2
        if a == UP:
            return self.air == 0
        if a == DOWN:
            return True  # yuvarlanırken tekrar AŞAĞI yuvarlanmayı uzatır
        return a != NOOP

    def _survive(self, plan: list[int], horizon: int) -> int:
        c = self.clone()
        for t in range(horizon):
            c.apply(plan[t] if t < len(plan) else NOOP)
            c.step()
            if c.state != PLAYING:
                return t
        return horizon

    # Uzmanın tepki payı (tık): bir eylemi "son mümkün andan" bu kadar önce yapar.
    # Zıplama/yuvarlanma pencereleri dar (~4-6 tık) olduğu için küçük; şerit değişimi
    # insanlar gibi erken yapılır. Pay, öğrenen ajana ±zamanlama toleransı bırakır.
    MARGIN = {LEFT: 8, RIGHT: 8, UP: 3, DOWN: 3}
    FOLLOW_GAPS = (3, 6, 10)
    POST_TICKS = 20
    _TAILS = [[]] + [[NOOP] * (g - 1) + [a1] for g in FOLLOW_GAPS for a1 in (LEFT, RIGHT, UP, DOWN)]

    def _noop_prefixes(self, n: int) -> list["SubwaySim"]:
        """P[d] = d tık hiçbir şey yapmadan ilerlemiş kopya (ölünceye kadar). Hız için önbellek."""
        out = [self]
        c = self.clone()
        for _ in range(1, n):
            c.apply(NOOP)
            c.step()
            if c.state != PLAYING:
                break
            out.append(c.clone())
        return out

    def _feasible(self, a: int, delay: int, prefixes: list["SubwaySim"], follow: bool = True) -> bool:
        """`delay` tık bekleyip `a` yapmak (gerekirse sonra tek bir ek eylemle) hayatta tutar mı?

        * Plan, eylemden sonra POST_TICKS boyunca denetlenir. Ufuk eyleme göre sabittir;
          böylece karar zamanla tutarlıdır (t anında d gecikmeyle uygun olan, t+1 anında
          d-1 gecikmeyle de uygundur). Kayan ufuk kullanmak uzmanın "beklerim" deyip sonra
          hiçbir şey yapamamasına yol açıyordu.
        * `a` GEREKLİ olmalı: aynı plan `a` yerine NOOP ile de kurtarıyorsa sayılmaz
          (yoksa "YUKARI, sonra SOL" gibi işe yaramayan ilk eylemler üretilir).
        """
        if delay >= len(prefixes):
            return False  # o ana kadar zaten ölünüyor
        c = prefixes[delay]
        h = self.POST_TICKS
        for tail in (self._TAILS if follow else self._TAILS[:1]):
            if c._survive([a] + tail, h) >= h and c._survive([NOOP] + tail, h) < h:
                return True
        return False

    def expert(self, skill: float = 0.97) -> int:
        """Oyunun iç durumunu görüp ileriye doğru arama yaparak oynayan uzman ('insan').

        Kural (insana benzer, görüntüden öğrenilebilir):
          1. Hiçbir şey yapmamak ufuk boyunca güvenliyse NOOP.
          2. Gerekli bir eylem MARGIN tık veya daha SONRA yapıldığında da yetiyorsa bekle.
             Böylece eylem, mümkün olan son andan ~MARGIN tık önce yapılır; ajan biraz
             geç kalsa da hayatta kalır (zamanlama toleransı).
          3. Şimdi yapılınca kurtaran gerekli bir eylem varsa onu yap (ek eylem
             gerektirmeyen tercih edilir).
          4. Yoksa ama daha sonra kurtaran bir eylem varsa bekle (ör. yan şeritteki
             tren geçince şerit değiştir).
        Eski sürümde 2. adım yalnızca tek bir gecikme için bakıyordu ve ilk eylemin
        gerekli olup olmadığı denetlenmiyordu: uzman tehlike anında YUKARI/AŞAĞI/SOL/SAĞ
        arasında her tık gidip geliyordu (titreme). Model bu titremeyi öğreniyor, tehlikeye
        verilen İLK tepkiyi öğrenemiyordu (kapalı döngüde ajan hiç eylem yapmıyordu).
        """
        if self.state != PLAYING:
            return NOOP
        horizon = 26
        if self._survive([], horizon) >= horizon:
            return NOOP
        if self.erng.random() > skill:
            return NOOP  # dalgınlık / hata (ayrı RNG: oyunun engel dizisini değiştirmesin)
        acts = (LEFT, RIGHT, UP, DOWN)
        last_d = horizon - 4
        P = self._noop_prefixes(last_d)
        # 2) sonra da yapılabilir mi? (önce ucuz: ek eylemsiz planlar)
        for follow in (False, True):
            for a in acts:
                for d in range(self.MARGIN[a], last_d):
                    if self._feasible(a, d, P, follow):
                        return NOOP
        # 3) şimdi
        useful = [a for a in acts if self.effective(a)]
        for follow in (False, True):
            for a in useful:
                if self._feasible(a, 0, P, follow):
                    return a
        # 4) biraz sonra
        for a in acts:
            for d in range(1, self.MARGIN[a]):
                if self._feasible(a, d, P):
                    return NOOP
        # kurtuluş yok: en uzun hayatta kalanı seç
        best_a, best_v = NOOP, self._survive([], horizon)
        for a in useful:
            v = self._survive([a], horizon)
            if v > best_v:
                best_a, best_v = a, v
        return best_a

    # --------------------------------------------------------------- çizim
    def render(self) -> np.ndarray:
        img = np.empty((OBS_H, OBS_W, 3), np.uint8)
        if self.state in (PLAYING, SAVE_ME):
            img[:] = (95, 85, 80)
            off = int(self.tick * self.speed) % 16
            for x in LANES_X:
                img[:, x - 9:x - 7] = (150, 140, 130)
                img[:, x + 7:x + 9] = (150, 140, 130)
                for y in range(-16 + off, OBS_H, 16):
                    img[max(0, y):max(0, y + 3), x - 9:x + 9] = (120, 90, 60)
            for o in self.obs:
                top, bot = int(o.y - OB_H[o.kind]), int(o.y)
                x = LANES_X[o.lane]
                y0, y1 = max(0, top), min(OBS_H, bot)
                if y1 > y0:
                    img[y0:y1, x - 10:x + 10] = OB_COL[o.kind]
                    if o.kind == TRAIN:
                        img[y0:y1:6, x - 7:x + 7] = (240, 220, 200)
                    if o.kind == HIGH:
                        img[y0:y1, x - 10:x + 10:4] = (250, 250, 250)
            px = int(self.px)
            if self.air:
                img[PLAYER_Y1 + 2:PLAYER_Y1 + 5, px - 5:px + 5] = (40, 40, 40)  # gölge
                img[PLAYER_Y0 - 8:PLAYER_Y1 - 6, px - 6:px + 6] = (60, 230, 90)
            elif self.roll:
                img[PLAYER_Y0 + 6:PLAYER_Y1, px - 7:px + 7] = (30, 150, 60)
            else:
                img[PLAYER_Y0:PLAYER_Y1, px - 5:px + 5] = (60, 210, 80)
            if self.hover:
                img[PLAYER_Y1:PLAYER_Y1 + 3, px - 8:px + 8] = (250, 80, 220)
            # skor
            sc = min(OBS_W - 4, self.run_ticks // 20)
            img[3:7, 2:2 + sc] = (255, 255, 255)
            if self.state == SAVE_ME:
                img[:] = (img * 0.4).astype(np.uint8)
                img[55:105, 15:81] = (230, 140, 30)
                img[140:152, 30:66] = (200, 200, 200)
        elif self.state == GAME_OVER:
            img[:] = (30, 60, 140)
            img[20:110, 10:86] = (240, 240, 250)
            img[128:146, 26:70] = (60, 200, 60)
        else:  # MENU
            img[:] = (120, 190, 240)
            img[60:120, 30:66] = (60, 210, 80)
            img[130:150, 20:76] = (250, 220, 40)
        return img


class SimDevice(Device):
    """Simülatörü Device arayüzüyle sunar.

    human: 'expert' -> uzman insan gibi oynar (kayıt için)
           'intervene' -> sadece ajan hata yapacakken müdahale eder (DAgger)
           None -> insan yok
    """

    def __init__(self, seed: int = 0, human: str | None = None, skill: float = 0.97,
                 auto_restart: bool = False):
        self.sim = SubwaySim(seed)
        self.human = human
        self.skill = skill
        self.auto_restart = auto_restart
        self.pending: int = NOOP
        self.agent_recent: list[int] = []
        self.hq: list[tuple[int, int]] = []
        self.info = {"screen_w": 1080, "screen_h": 1800, "sim": True}

    @property
    def realtime(self) -> bool:
        return False

    def next_frame(self, timeout: float = 2.0) -> P.Frame:
        s = self.sim
        a = self.pending
        self.pending = NOOP
        t_ns = s.tick * TICK_NS
        if self.human and s.state == PLAYING:
            e = s.expert(self.skill)
            if self.human == "expert" and e != NOOP:
                a = e
                self.hq.append((t_ns + 1, e))
            elif self.human == "intervene" and e != NOOP and e not in self.agent_recent[-3:] and a != e:
                # ajan yapmadıysa insan devreye girer
                if a == NOOP or a in (UP, DOWN) or e in (LEFT, RIGHT):
                    a = e
                    self.hq.append((t_ns + 1, e))
        s.apply(a)
        self.agent_recent = (self.agent_recent + [a])[-6:]
        s.step()
        if self.auto_restart and s.state != PLAYING:
            if s.state == SAVE_ME:
                s.tap(0.5, 0.9)
            elif s.state == GAME_OVER:
                s.tap(0.5, 0.85)
            else:
                s.tap(0.5, 0.5)
        img = s.render()
        return P.Frame(img, s.tick * TICK_NS, s.tick * 50, s.tick)

    def act(self, action: int) -> None:
        self.pending = action

    def tap(self, x: float, y: float) -> None:
        self.sim.tap(x, y)

    def human_actions(self):
        o, self.hq = self.hq, []
        return o

    def upload(self, name, data):
        pass

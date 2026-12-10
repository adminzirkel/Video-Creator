#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Ruhevideo – erzeugt Meditations- und Entspannungsvideos für YouTube und Instagram.

Klänge (Regen, Gewitter, weißes Rauschen, Klangschalen) und Hintergründe werden
komplett selbst berechnet. Es werden keine fremden Aufnahmen verwendet.

Beispiele:
    python ruhevideo.py regen --minuten 10
    python ruhevideo.py gewitter --minuten 60 --titel "Gewitter zum Einschlafen"
    python ruhevideo.py klangschalen --format hoch --minuten 1
    python ruhevideo.py regen --bild mein_foto.jpg
    python ruhevideo.py rauschen --loop mein_clip.mp4
    python ruhevideo.py regen+klangschalen --minuten 30
    python ruhevideo.py auftraege.json

Benötigt: Python 3.9+, numpy, opencv-python-headless, Pillow und FFmpeg.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections import deque
from datetime import datetime
from pathlib import Path

try:
    import numpy as np
    import cv2
    from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps
except ImportError as _fehler:
    sys.exit(f"Fehlende Bibliothek: {_fehler.name}\n"
             "Bitte installieren mit:  pip install -r requirements.txt")


# ---------------------------------------------------------------------------
# Grundeinstellungen
# ---------------------------------------------------------------------------

SR = 48000            # Abtastrate des Tons (Hz)
FPS = 30              # Bilder pro Sekunde
BLOCK = 2 ** 17       # Ton wird in Blöcken von ca. 2,7 Sekunden berechnet
ZIEL_LUFS = -18.0     # Ziel-Lautheit (YouTube regelt erst ab -14 LUFS herunter)
NEBEN_DB = -6.0       # Weitere Klänge in einer Kombination (z. B. regen+klangschalen)
FORMATE = {"quer": (1920, 1080), "hoch": (1080, 1920)}
KLAENGE = ("regen", "gewitter", "rauschen", "klangschalen")
LOOP_SEKUNDEN = {"regen": 20, "gewitter": 45, "rauschen": 30, "klangschalen": 30}
BILD_LOOP_SEKUNDEN = 30   # Länge der Zoom-Bewegung bei --bild
LOOP_VIDEO_MAX = 60       # --loop: höchstens so viele Sekunden des Clips verwenden
TAU = 2.0 * np.pi


def _sanft(x):
    """Weicher Übergang 0..1 (smoothstep)."""
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


# ===========================================================================
# TON
# ===========================================================================

def _form(n, neigung=0.0, tief=None, hoch=None):
    """Frequenzgang für gefärbtes Rauschen.

    neigung: dB pro Oktave (0 = weiß, -3 = rosa, -6 = braun)
    tief/hoch: Hoch- bzw. Tiefpass-Grenze in Hz (sanft, 12 dB/Oktave)
    Das Ergebnis ist so skaliert, dass das Rauschen den Effektivwert 1 hat.
    """
    f = np.fft.rfftfreq(n, 1.0 / SR)
    f[0] = f[1]
    g = (f / 1000.0) ** (neigung / 6.0206)
    if tief:
        g /= np.sqrt(1.0 + (tief / f) ** 4)
    if hoch:
        g /= np.sqrt(1.0 + (f / hoch) ** 4)
    g[0] = 0.0
    g *= n / (2.0 * np.sqrt(np.sum(g ** 2)))
    return g


def rauschen_stueck(rng, n, kanaele, neigung=0.0, tief=None, hoch=None):
    """Ein Stück gefärbtes Rauschen der Länge n (Form: kanaele × n)."""
    g = _form(n, neigung, tief, hoch)
    spek = rng.standard_normal((kanaele, g.size)) + 1j * rng.standard_normal((kanaele, g.size))
    return np.fft.irfft(spek * g, n).astype(np.float32)


class Ueberhang:
    """Merkt sich Klänge, die über das Ende eines Blocks hinausragen."""

    def __init__(self):
        self.puffer = np.zeros((2, 0), np.float32)

    def einsetzen(self, aus):
        """Gespeicherten Überhang am Blockanfang einfügen."""
        n = aus.shape[1]
        m = min(n, self.puffer.shape[1])
        if m:
            aus[:, :m] += self.puffer[:, :m]
        self.puffer = self.puffer[:, m:]

    def hinzu(self, aus, versatz, signal):
        """Signal ab Position 'versatz' einfügen; der Rest kommt in den nächsten Block."""
        n = aus.shape[1]
        ende = versatz + signal.shape[1]
        if ende <= n:
            aus[:, versatz:ende] += signal
            return
        k = n - versatz
        if k > 0:
            aus[:, versatz:] += signal[:, :k]
            rest = signal[:, k:]
        else:
            rest = signal
        if self.puffer.shape[1] < rest.shape[1]:
            neu = np.zeros((2, rest.shape[1]), np.float32)
            neu[:, :self.puffer.shape[1]] = self.puffer
            self.puffer = neu
        self.puffer[:, :rest.shape[1]] += rest


class Rauschquelle:
    """Endloses gefärbtes Stereo-Rauschen ohne hörbare Nahtstellen.

    Es werden kurze Rauschstücke mit einem Sinusfenster überblendet; dadurch bleibt
    die Lautstärke konstant und es entstehen keine Klicks.
    """

    RAHMEN = 2 ** 15

    def __init__(self, rng, neigung=0.0, tief=None, hoch=None, korrelation=0.0):
        self.rng = rng
        self.g = _form(self.RAHMEN, neigung, tief, hoch)
        self.a = math.sqrt(1.0 - korrelation)
        self.b = math.sqrt(korrelation)
        self.fenster = np.sin(np.pi * (np.arange(self.RAHMEN) + 0.5) / self.RAHMEN).astype(np.float32)
        self.rest = np.zeros((2, self.RAHMEN // 2), np.float32)
        self.vorrat = np.zeros((2, 0), np.float32)
        self._rahmen()   # Vorlauf, damit es sofort mit voller Lautstärke beginnt

    def _rahmen(self):
        spek = (self.rng.standard_normal((3, self.g.size))
                + 1j * self.rng.standard_normal((3, self.g.size)))
        x = np.fft.irfft(spek * self.g, self.RAHMEN).astype(np.float32)
        st = np.stack([self.a * x[0] + self.b * x[2], self.a * x[1] + self.b * x[2]]) * self.fenster
        h = self.RAHMEN // 2
        aus = self.rest + st[:, :h]
        self.rest = st[:, h:]
        return aus

    def lesen(self, n):
        teile = [self.vorrat]
        laenge = self.vorrat.shape[1]
        while laenge < n:
            r = self._rahmen()
            teile.append(r)
            laenge += r.shape[1]
        alles = np.concatenate(teile, axis=1)
        self.vorrat = alles[:, n:]
        return alles[:, :n]


class Schwankung:
    """Langsame, natürliche Lautstärkeschwankung, stetig über die ganze Dauer."""

    def __init__(self, rng, perioden, tiefe_db):
        self.p = [p * rng.uniform(0.7, 1.3) for p in perioden]
        self.phi = rng.uniform(0, TAU, len(self.p))
        self.tiefe = tiefe_db

    def __call__(self, t):
        s = sum(np.sin(TAU * t / p + f) for p, f in zip(self.p, self.phi)) / math.sqrt(len(self.p))
        return (10.0 ** (self.tiefe * s / 20.0)).astype(np.float32)


class Hall:
    """Einfacher Raumhall (Faltung mit einem berechneten Nachhall)."""

    def __init__(self, rng, t60=3.0, laenge=3.6, hoch=6000):
        n = int(laenge * SR)
        ir = rauschen_stueck(rng, n, 2, 0.0, 120, hoch)
        t = np.arange(n) / SR
        ir *= np.exp(-6.9078 * t / t60).astype(np.float32)
        vor = int(0.025 * SR)
        ir = np.concatenate([np.zeros((2, vor), np.float32), ir[:, :n - vor]], axis=1)
        ir /= np.sqrt(np.sum(ir ** 2, axis=1, keepdims=True))
        self.ir = ir
        self.spek = {}
        self.ueber = Ueberhang()

    def __call__(self, x):
        n = x.shape[1]
        m = n + self.ir.shape[1] - 1
        nfft = 1 << (m - 1).bit_length()
        if nfft not in self.spek:
            self.spek[nfft] = np.fft.rfft(self.ir, nfft)
        y = np.fft.irfft(np.fft.rfft(x, nfft) * self.spek[nfft], nfft)[:, :m].astype(np.float32)
        aus = np.zeros((2, n), np.float32)
        self.ueber.einsetzen(aus)
        self.ueber.hinzu(aus, 0, y)
        return aus


class Klang:
    """Grundgerüst für alle Klänge. Jeder Klang liefert blockweise Stereo-Ton."""

    name = "klang"

    def __init__(self, rng):
        self.rng = rng
        self.ueber = Ueberhang()

    def block(self, n, t0):
        aus = np.zeros((2, n), np.float32)
        self.ueber.einsetzen(aus)
        self.fuellen(aus, t0)
        return aus

    def fuellen(self, aus, t0):
        raise NotImplementedError

    def beschreibung(self):
        return {}

    # Viele kurze Einzelklänge (z. B. Tropfen) auf einmal einfügen
    def _impulse(self, aus, rate, kerne, pegel, cache):
        n = aus.shape[1]
        anzahl = self.rng.poisson(rate * n / SR)
        if anzahl == 0:
            return
        pos = self.rng.integers(0, n, anzahl)
        amp = self.rng.lognormal(0.0, 0.7, anzahl) * pegel
        pan = self.rng.uniform(0.05, 0.95, anzahl) * (np.pi / 2)
        welcher = self.rng.integers(0, len(kerne), anzahl)
        klen = max(len(k) for k in kerne)
        m = n + klen - 1
        nfft = 1 << (m - 1).bit_length()
        spek = None
        for i, kern in enumerate(kerne):
            wahl = welcher == i
            if not wahl.any():
                continue
            imp = np.zeros((2, n), np.float32)
            np.add.at(imp[0], pos[wahl], amp[wahl] * np.cos(pan[wahl]))
            np.add.at(imp[1], pos[wahl], amp[wahl] * np.sin(pan[wahl]))
            schluessel = (i, nfft)
            if schluessel not in cache:
                cache[schluessel] = np.fft.rfft(kern, nfft)
            s = np.fft.rfft(imp, nfft) * cache[schluessel]
            spek = s if spek is None else spek + s
        y = np.fft.irfft(spek, nfft)[:, :m].astype(np.float32)
        self.ueber.hinzu(aus, 0, y)


# --- Regen -----------------------------------------------------------------

def _tropfen_kern(rng, hell):
    """Kurzer Aufprall eines Tropfens (gefiltertes Knacken)."""
    n = int(0.03 * SR)
    t = np.arange(n) / SR
    fc = rng.uniform(1500, 3500) * (1.0 + 0.8 * hell)
    x = rauschen_stueck(rng, n, 1, 0.0, fc / 1.8, fc * 1.8)[0]
    tau = rng.uniform(0.002, 0.007)
    k = x * np.exp(-t / tau) * (1.0 - np.exp(-t / 0.0004))
    return (k / (np.max(np.abs(k)) + 1e-9)).astype(np.float32)


def _plink_kern(rng):
    """Tropfen in einer Pfütze: kurzer Ton mit leicht steigender Tonhöhe."""
    n = int(0.09 * SR)
    t = np.arange(n) / SR
    f0 = rng.uniform(1200, 3200)
    f = f0 * (1.0 + rng.uniform(0.1, 0.4) * (1.0 - np.exp(-t / 0.02)))
    phase = TAU * np.cumsum(f) / SR
    tau = rng.uniform(0.012, 0.03)
    k = np.sin(phase) * np.exp(-t / tau) * (1.0 - np.exp(-t / 0.0005))
    return (k / (np.max(np.abs(k)) + 1e-9)).astype(np.float32)


class Regen(Klang):
    name = "regen"

    def __init__(self, rng, dauer, staerke=None):
        super().__init__(rng)
        s = rng.uniform(0.25, 1.0) if staerke is None else staerke
        hell = rng.uniform(0.0, 1.0)
        self.s, self.hell = s, hell
        # Rauschen des Regens (Grundteppich) und dumpfes Prasseln (Dach, Boden)
        self.bett = Rauschquelle(rng, neigung=-2.0 - 1.5 * (1 - hell), tief=150,
                                 hoch=4500 + 6000 * hell, korrelation=0.15)
        self.dumpf = Rauschquelle(rng, neigung=-5.0, tief=35, hoch=380, korrelation=0.6)
        self.p_bett = 0.30 + 0.25 * s
        self.p_dumpf = 0.10 + 0.20 * rng.random()
        self.mod = Schwankung(rng, (19, 43, 97), 1.0 + 1.5 * rng.random())
        # Einzelne Tropfen
        self.rate_tropfen = 40 + 160 * s
        self.p_tropfen = 0.10 + 0.05 * (1 - s)
        self.rate_plink = rng.uniform(0.5, 4.0)
        self.p_plink = 0.04 * rng.uniform(0.5, 1.5)
        self.kerne = [_tropfen_kern(rng, hell) for _ in range(5)]
        self.plinks = [_plink_kern(rng) for _ in range(3)]
        self._cache_t, self._cache_p = {}, {}

    def fuellen(self, aus, t0):
        n = aus.shape[1]
        t = t0 + np.arange(n) / SR
        m = self.mod(t)
        aus += (self.bett.lesen(n) * self.p_bett + self.dumpf.lesen(n) * self.p_dumpf) * m
        mm = float(m.mean())
        self._impulse(aus, self.rate_tropfen * mm, self.kerne, self.p_tropfen, self._cache_t)
        self._impulse(aus, self.rate_plink, self.plinks, self.p_plink, self._cache_p)

    def beschreibung(self):
        stufe = "leicht" if self.s < 0.5 else ("mittel" if self.s < 0.78 else "stark")
        farbe = "dunkel" if self.hell < 0.35 else ("mittel" if self.hell < 0.7 else "hell")
        return {"regenstaerke": f"{stufe} ({self.s:.2f})", "klangfarbe": farbe,
                "tropfen_pro_sekunde": round(self.rate_tropfen),
                "pfuetzen_tropfen_pro_sekunde": round(self.rate_plink, 1)}


# --- Gewitter --------------------------------------------------------------

def donner_klang(rng, staerke, entfernung):
    """Ein Donner. entfernung: 0 = nah (knallt), 1 = weit weg (dumpfes Grollen)."""
    dauer = rng.uniform(7.0, 15.0) + 3.0 * entfernung
    n = int(dauer * SR)
    t = np.arange(n) / SR
    grollen = rauschen_stueck(rng, n, 3, neigung=-4.0, tief=22, hoch=900 - 700 * entfernung)
    k = 0.5
    grollen = np.stack([math.sqrt(1 - k) * grollen[0] + math.sqrt(k) * grollen[2],
                        math.sqrt(1 - k) * grollen[1] + math.sqrt(k) * grollen[2]])
    anstieg = 0.05 + 1.1 * entfernung
    huelle = (1.0 - np.exp(-t / anstieg)) * np.exp(-t / (dauer / 4.5))
    rollen = np.full(n, 0.35)
    for _ in range(rng.integers(3, 8)):
        c = rng.uniform(0.0, 0.6 * dauer)
        w = rng.uniform(0.25, 1.3)
        rollen += rng.uniform(0.3, 1.0) * np.exp(-0.5 * ((t - c) / w) ** 2)
    huelle *= rollen
    huelle /= huelle.max()
    sig = grollen * huelle.astype(np.float32)
    if entfernung < 0.35:  # naher Einschlag: zusätzlicher Knall
        kn = int(0.6 * SR)
        tk = np.arange(kn) / SR
        knall = rauschen_stueck(rng, kn, 2, 0.0, 300, 6000)
        h = np.zeros(kn)
        for _ in range(rng.integers(2, 5)):
            s0 = rng.uniform(0.0, 0.3)
            h += np.where(tk >= s0, np.exp(-(tk - s0) / rng.uniform(0.04, 0.12)), 0.0) * rng.uniform(0.5, 1.0)
        sig[:, :kn] += knall * (h / h.max()).astype(np.float32) * 0.7 * (1.0 - entfernung)
    ende = int(0.5 * SR)
    sig[:, -ende:] *= np.linspace(1.0, 0.0, ende, dtype=np.float32)
    return sig * (0.9 * staerke)


class Gewitter(Regen):
    name = "gewitter"

    def __init__(self, rng, dauer, blitz_zeiten=None):
        super().__init__(rng, dauer, staerke=rng.uniform(0.6, 1.0))
        # Regen etwas zurücknehmen, damit der Donner Raum hat
        self.p_bett *= 0.55
        self.p_dumpf *= 0.7
        self.p_tropfen *= 0.55
        self.p_plink *= 0.55
        self.donner_pegel = 1.8
        liste = []
        # Donner passend zu den sichtbaren Blitzen (Schall kommt verzögert an)
        for tb in blitz_zeiten or []:
            if rng.random() < 0.85:
                verz = rng.uniform(0.4, 6.0)
                entf = min(1.0, verz / 7.0)
                liste.append((tb + verz, rng.uniform(0.7, 1.0) * (1.0 - 0.45 * entf), entf))
        # Zusätzlich fernes Grollen ohne sichtbaren Blitz
        mittel = 70.0 if blitz_zeiten else 35.0
        t = rng.uniform(5.0, 25.0)
        while t < dauer:
            entf = rng.uniform(0.55, 1.0) if blitz_zeiten else rng.uniform(0.1, 1.0)
            liste.append((t, rng.uniform(0.35, 0.8) * (1.0 - 0.4 * entf), entf))
            t += 12.0 + rng.exponential(mittel)
        self.donner = sorted(liste)
        self.idx = 0
        self.mit_blitzen = bool(blitz_zeiten)

    def fuellen(self, aus, t0):
        super().fuellen(aus, t0)
        n = aus.shape[1]
        t1 = t0 + n / SR
        while self.idx < len(self.donner) and self.donner[self.idx][0] < t1:
            ts, st, ent = self.donner[self.idx]
            self.idx += 1
            versatz = max(0, int(round((ts - t0) * SR)))
            self.ueber.hinzu(aus, versatz, donner_klang(self.rng, st, ent) * self.donner_pegel)

    def beschreibung(self):
        b = super().beschreibung()
        b["donner_anzahl"] = len(self.donner)
        b["donner_passend_zu_blitzen"] = self.mit_blitzen
        return b


# --- Weißes Rauschen -------------------------------------------------------

class Rauschen(Klang):
    name = "rauschen"

    def __init__(self, rng, dauer):
        super().__init__(rng)
        self.hoch = rng.uniform(8000, 15000)      # sanft abgerundete Höhen
        self.neigung = rng.uniform(-1.0, 0.0)     # fast weiß
        self.q = Rauschquelle(rng, self.neigung, tief=25, hoch=self.hoch, korrelation=0.1)
        self.mod = Schwankung(rng, (31, 71), 0.5)

    def fuellen(self, aus, t0):
        n = aus.shape[1]
        t = t0 + np.arange(n) / SR
        aus += self.q.lesen(n) * 0.3 * self.mod(t)

    def beschreibung(self):
        return {"hoehen_bis_hz": round(self.hoch), "neigung_db_pro_oktave": round(self.neigung, 2)}


# --- Klangschalen ----------------------------------------------------------

TEILTOENE = np.array([1.0, 2.78, 5.17, 8.21, 11.8])   # typische Obertöne einer Klangschale
TONLEITER = [1.0, 9 / 8, 5 / 4, 3 / 2, 5 / 3, 2.0, 9 / 4, 5 / 2]
NOTEN = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "H"]


def _notenname(f):
    m = int(round(12 * math.log2(f / 440.0) + 69))
    return f"{NOTEN[m % 12]}{m // 12 - 1}"


class Schale:
    """Eine Klangschale mit eigener Tonhöhe, Schwebung und Abklingzeit."""

    def __init__(self, rng, f0):
        self.f0 = f0
        self.verh = TEILTOENE * (1.0 + rng.normal(0.0, 0.012, 5))
        self.verh[0] = 1.0
        groesse = (220.0 / f0) ** 0.6             # tiefe Schalen klingen länger
        self.t60 = np.array([32, 18, 10, 6, 3.5]) * groesse * rng.uniform(0.8, 1.2)
        self.amp = np.array([1.0, 0.55, 0.28, 0.13, 0.06]) * rng.uniform(0.7, 1.3, 5)
        self.amp[0] = 1.0
        self.schweb = rng.uniform(0.3, 1.6) * self.verh ** 0.6   # typisches "Wah-wah"
        self.beta = rng.uniform(0.35, 0.85, 5)
        self.pan = rng.uniform(0.25, 0.75)
        self.breite = rng.uniform(0.4, 1.2)

    def klang(self, rng, staerke, singen=False):
        if singen:   # am Rand gerieben: Ton schwillt langsam an
            anstieg, halten = rng.uniform(4, 8), rng.uniform(2, 6)
            teile, amps = 3, np.array([1.0, 0.35, 0.12])
            laenge = anstieg + halten + min(40.0, self.t60[0] * 0.8)
        else:        # angeschlagen
            teile = 5
            amps = self.amp * staerke ** (0.5 * np.arange(5))
            laenge = min(45.0, self.t60[0])
        n = int(laenge * SR)
        aus = np.zeros((2, n), np.float32)
        for k in range(teile):
            nk = n if singen else min(n, int(self.t60[k] * 1.05 * SR))
            t = np.arange(nk) / SR
            if singen:
                nach = t - (anstieg + halten)
                huelle = _sanft(t / anstieg) * np.where(nach > 0, np.exp(-6.9078 * np.maximum(nach, 0) / (self.t60[k] * 0.8)), 1.0)
                huelle *= 1.0 + 0.08 * np.sin(TAU * rng.uniform(0.4, 0.9) * t + rng.uniform(0, TAU))
            else:
                huelle = np.exp(-6.9078 * t / self.t60[k]) * (1.0 - np.exp(-t / 0.003))
            f1 = self.f0 * self.verh[k]
            f2 = f1 + self.schweb[k]
            p1, p2 = rng.uniform(0, TAU, 2)
            th1 = TAU * f1 * t + p1
            th2 = TAU * f2 * t + p2
            d = self.breite
            a = amps[k] * huelle
            aus[0, :nk] += (a * (np.cos(th1) + self.beta[k] * np.cos(th2))).astype(np.float32)
            aus[1, :nk] += (a * (np.cos(th1 + d) + self.beta[k] * np.cos(th2 - d))).astype(np.float32)
        if not singen:   # weicher Anschlag des Klöppels
            kn = int(0.015 * SR)
            klick = rauschen_stueck(rng, kn, 1, 0.0, 200, 3000)[0]
            klick *= np.exp(-np.arange(kn) / (0.003 * SR)).astype(np.float32)
            aus[:, :kn] += klick * 0.05 * staerke
        aus[0] *= math.cos(self.pan * np.pi / 2) * math.sqrt(2)
        aus[1] *= math.sin(self.pan * np.pi / 2) * math.sqrt(2)
        ende = int(0.05 * SR)
        aus[:, -ende:] *= np.linspace(1.0, 0.0, ende, dtype=np.float32)
        return aus * (0.25 * (staerke if not singen else 0.8))


class Klangschalen(Klang):
    name = "klangschalen"

    def __init__(self, rng, dauer):
        super().__init__(rng)
        self.grund = rng.uniform(140, 230)
        anzahl = int(rng.integers(3, 6))
        stufen = sorted(rng.choice(len(TONLEITER), anzahl, replace=False))
        self.schalen = [Schale(rng, self.grund * TONLEITER[s]) for s in stufen]
        self.mittel = rng.uniform(10.0, 20.0)   # mittlerer Abstand der Anschläge
        self.anschlaege = []
        t = rng.uniform(1.5, 3.5)
        letzte = -1
        while t < dauer - 8.0:
            wahl = [i for i in range(anzahl) if i != letzte] or [0]
            i = int(rng.choice(wahl))
            singen = rng.random() < 0.15
            st = rng.uniform(0.55, 1.0)
            self.anschlaege.append((t, i, st, singen))
            if not singen and rng.random() < 0.15:   # gelegentlich zwei Schalen kurz nacheinander
                j = int(rng.choice([x for x in range(anzahl) if x != i] or [i]))
                self.anschlaege.append((t + rng.uniform(1.5, 4.0), j, st * 0.7, False))
            letzte = i
            t += self.mittel * rng.uniform(0.6, 1.5) + (6.0 if singen else 0.0)
        self.anschlaege.sort()
        self.idx = 0
        self.drone = rng.random() < 0.6   # leiser Grundton im Hintergrund
        self.drone_phase = rng.uniform(0, TAU, 2)
        self.drone_per = rng.uniform(40, 70, 2)
        self.luft = Rauschquelle(rng, -3.0, 60, 3000, 0.3)
        self.hall = Hall(rng, t60=rng.uniform(2.5, 3.8))
        self.nass = rng.uniform(0.25, 0.45)

    def fuellen(self, aus, t0):
        n = aus.shape[1]
        t1 = t0 + n / SR
        while self.idx < len(self.anschlaege) and self.anschlaege[self.idx][0] < t1:
            ts, i, st, singen = self.anschlaege[self.idx]
            self.idx += 1
            versatz = max(0, int(round((ts - t0) * SR)))
            self.ueber.hinzu(aus, versatz, self.schalen[i].klang(self.rng, st, singen))
        t = t0 + np.arange(n) / SR
        if self.drone:
            d = np.zeros(n)
            for f, a, ph, per in ((self.grund / 2, 1.0, self.drone_phase[0], self.drone_per[0]),
                                  (self.grund * 3 / 4, 0.5, self.drone_phase[1], self.drone_per[1])):
                d += a * np.sin(TAU * f * t + ph) * (0.6 + 0.4 * np.sin(TAU * t / per + ph))
            aus += (d * 0.008).astype(np.float32)
        aus += self.luft.lesen(n) * 0.002
        nass = self.hall(aus)
        aus *= 0.9
        aus += nass * self.nass

    def beschreibung(self):
        return {"schalen": [f"{_notenname(s.f0)} ({s.f0:.0f} Hz)" for s in self.schalen],
                "mittlerer_abstand_s": round(self.mittel, 1),
                "anschlaege": len(self.anschlaege),
                "grundton_im_hintergrund": self.drone}


def baue_klaenge(namen, seed, dauer, blitz_zeiten):
    klaenge = []
    for i, name in enumerate(namen):
        rng = np.random.default_rng([seed, 100 + i])
        if name == "regen":
            klaenge.append(Regen(rng, dauer))
        elif name == "gewitter":
            klaenge.append(Gewitter(rng, dauer, blitz_zeiten))
        elif name == "rauschen":
            klaenge.append(Rauschen(rng, dauer))
        elif name == "klangschalen":
            klaenge.append(Klangschalen(rng, dauer))
    return klaenge


# --- Mischen, Lautheit, Ausgabe -------------------------------------------

def begrenzen(x, schwelle=0.85, decke=0.92):
    """Notbremse: rundet einzelne Spitzen weich ab (greift nur selten)."""
    a = np.abs(x)
    ueber = a > schwelle
    if ueber.any():
        k = decke - schwelle
        x[ueber] = np.sign(x[ueber]) * (schwelle + k * np.tanh((a[ueber] - schwelle) / k))
    return x


def _laufendes_minimum(x, k):
    """Minimum über jeweils k aufeinanderfolgende Werte (schnelles Verfahren)."""
    n = x.size
    m = -(-(n + k) // k) * k
    p = np.ones(m, np.float32)
    p[:n] = x
    b = p.reshape(-1, k)
    vor = np.minimum.accumulate(b, axis=1).ravel()
    nach = np.minimum.accumulate(b[:, ::-1], axis=1)[:, ::-1].ravel()
    return np.minimum(nach[:n - k + 1], vor[k - 1:n])


class Begrenzer:
    """Vorausschauender Begrenzer: senkt die Lautstärke kurz VOR einer lauten Spitze
    (z. B. Donnerschlag) sanft ab und hebt sie danach wieder an. Anders als ein
    einfaches Abschneiden verzerrt das nicht."""

    def __init__(self, decke=0.79, voraus_ms=30, halten_ms=120):
        self.decke = decke
        self.R = int(SR * voraus_ms / 1000)
        self.H = int(SR * halten_ms / 1000)
        self.x = np.zeros((2, 0), np.float32)
        self.g_alt = np.ones(self.R + self.H, np.float32)

    def __call__(self, block):
        self.x = np.concatenate([self.x, block], axis=1)
        c = self.x.shape[1] - self.R          # so viele Proben können ausgegeben werden
        if c <= 0:
            return np.zeros((2, 0), np.float32)
        g = np.minimum(1.0, self.decke / np.maximum(np.abs(self.x).max(axis=0), 1e-9)).astype(np.float32)
        g_voll = np.concatenate([self.g_alt, g])
        aus = self.x[:, :c]
        if g_voll.min() < 1.0:
            m = _laufendes_minimum(g_voll, self.H + self.R + 1)[:c + self.R]
            s = np.concatenate([[0.0], np.cumsum(m, dtype=np.float64)])
            faktor = ((s[self.R + 1:] - s[:-self.R - 1]) / (self.R + 1)).astype(np.float32)
            aus = aus * faktor[:c]
        self.g_alt = g_voll[c:c + self.R + self.H]
        self.x = self.x[:, c:]
        return begrenzen(aus.copy())

    def rest(self):
        n = self.x.shape[1]
        return self(np.zeros((2, self.R), np.float32))[:, :n]


def ton_bloecke(klaenge, pegel, gesamt, mit_blenden=True, mit_begrenzer=True):
    """Liefert den fertigen Ton blockweise (Form 2 × n, insgesamt genau 'gesamt' Proben)."""
    ein, aus_ = int(4 * SR), int(6 * SR)
    begrenzer = Begrenzer() if mit_begrenzer else (lambda b: b)
    pos = 0
    while pos < gesamt:
        n = min(BLOCK, gesamt - pos)
        t0 = pos / SR
        mix = np.zeros((2, n), np.float32)
        for k, g in zip(klaenge, pegel):
            mix += k.block(n, t0) * g
        if mit_blenden and (pos < ein or pos + n > gesamt - aus_):
            idx = np.arange(pos, pos + n)
            x = np.minimum(idx / ein, (gesamt - idx) / aus_)
            mix *= _sanft(x).astype(np.float32)
        yield begrenzer(mix)
        pos += n
    if mit_begrenzer:
        yield begrenzer.rest()


def lautheit_messen(ton):
    """Misst die Lautheit (LUFS) mit FFmpeg."""
    cmd = ["ffmpeg", "-hide_banner", "-nostats", "-f", "f32le", "-ar", str(SR), "-ac", "2",
           "-i", "-", "-af", "loudnorm=print_format=json", "-f", "null", "-"]
    r = subprocess.run(cmd, input=np.ascontiguousarray(ton.T).astype("<f4").tobytes(),
                       capture_output=True)
    m = re.findall(r'"input_i"\s*:\s*"(-?[\d.]+|-inf)"', r.stderr.decode("utf-8", "replace"))
    if not m or m[-1] == "-inf":
        return None
    return float(m[-1])


def pegel_bestimmen(namen, seed, dauer, blitz_zeiten):
    """Probelauf: jeden Klang 60 s berechnen, messen und auf Ziel-Lautheit bringen."""
    probe = int(min(dauer, 60.0) * SR)
    pegel, gemessen = [], []
    for i, name in enumerate(namen):
        # Gleicher Zufall wie im echten Lauf (Reihenfolge der Klänge beachten)
        k = baue_klaenge(namen, seed, dauer, blitz_zeiten)[i]
        teile = list(ton_bloecke([k], [1.0], probe, mit_blenden=False, mit_begrenzer=False))
        lufs = lautheit_messen(np.concatenate(teile, axis=1))
        gemessen.append(lufs)
        db = 0.0 if lufs is None else float(np.clip(ZIEL_LUFS - lufs, -30, 30))
        if i > 0:
            db += NEBEN_DB
        pegel.append(10.0 ** (db / 20.0))
    return pegel, gemessen


# ===========================================================================
# BILD
# ===========================================================================

def hex_farbe(h):
    h = h.lstrip("#")
    return np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)], np.float32) / 255.0


def verlauf(h, w, oben, unten, kurve=1.0):
    y = (np.linspace(0, 1, h, dtype=np.float32) ** kurve)[:, None, None]
    return np.ascontiguousarray(np.broadcast_to(oben * (1 - y) + unten * y, (h, w, 3)), np.float32)


def vignette(h, w, staerke):
    y = np.linspace(-1, 1, h, dtype=np.float32)[:, None]
    x = np.linspace(-1, 1, w, dtype=np.float32)[None, :]
    d2 = (x ** 2 + y ** 2) / 2.0
    return (1.0 - staerke * d2)[..., None].astype(np.float32)


def periodisches_feld(rng, h, w, glaette=2.0):
    """Weiche, kachelbare Struktur (Nebel, Wolken) mit Werten um 0,5."""
    x = rng.standard_normal((h, w))
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.rfftfreq(w)[None, :]
    r = np.sqrt(fx ** 2 + fy ** 2) * min(h, w)
    spek = np.fft.rfft2(x) / np.sqrt(r ** 2 + 0.25) ** glaette
    spek[0, 0] = 0
    f = np.fft.irfft2(spek, s=(h, w))
    f = (f - f.mean()) / (f.std() + 1e-9)
    return np.clip(0.5 + 0.2 * f, 0, 1).astype(np.float32)


def verschieben(tex, dx, dy):
    """Kachelbare Textur um (dx, dy) Pixel verschieben (auch Bruchteile)."""
    ix, iy = math.floor(dx), math.floor(dy)
    fx, fy = dx - ix, dy - iy
    a = np.roll(tex, (iy, ix), axis=(0, 1))
    if fx:
        a = a * (1 - fx) + np.roll(a, 1, axis=1) * fx
    if fy:
        a = a * (1 - fy) + np.roll(a, 1, axis=0) * fy
    return a


class Blitze:
    """Blitze im Bild-Loop. Ihre Zeiten werden an den Ton weitergegeben (Donner)."""

    def __init__(self, L, rng, W=None, H=None):
        self.L = L
        sek = L / FPS
        anzahl = int(rng.integers(2, 4))
        self.liste = []
        for k in range(anzahl):
            t0 = (k + rng.uniform(0.15, 0.8)) * sek / anzahl
            pulse, dt = [], 0.0
            for _ in range(rng.integers(2, 5)):
                pulse.append((dt, rng.uniform(0.4, 1.0)))
                dt += rng.uniform(0.05, 0.16)
            strahl = blitz_strahl(rng, W, H) if (W and rng.random() < 0.5) else None
            self.liste.append({"t0": t0, "pulse": pulse, "staerke": rng.uniform(0.55, 1.0),
                               "strahl": strahl})

    @staticmethod
    def _einzel(b, t):
        s = 0.0
        for dt, a in b["pulse"]:
            d = t - b["t0"] - dt
            if 0.0 <= d < 2.5:   # kurzer heller Moment, dann schnelles Abklingen
                s += a * (math.exp(-max(0.0, d - 0.035) / 0.07) + 0.15 * math.exp(-d / 0.5))
        return 1.3 * s * b["staerke"]

    def helligkeit(self, i):
        t = (i % self.L) / FPS
        return min(1.5, sum(self._einzel(b, t) for b in self.liste))

    def strahlen(self, i):
        t = (i % self.L) / FPS
        for b in self.liste:
            if b["strahl"] is not None:
                s = self._einzel(b, t)
                if s > 0.05:
                    yield b["strahl"], min(1.0, s)

    def zeiten(self, dauer):
        sek = self.L / FPS
        aus = []
        for k in range(int(dauer / sek) + 1):
            for b in self.liste:
                t = k * sek + b["t0"]
                if t < dauer:
                    aus.append(t)
        return sorted(aus)


def blitz_strahl(rng, W, H):
    """Zeichnet einen verzweigten Blitzstrahl (einmalig, wird dann wiederverwendet)."""
    sk = min(W, H) / 1080.0
    x, y = rng.uniform(0.2, 0.8) * W, rng.uniform(0.04, 0.15) * H
    ziel = rng.uniform(0.5, 0.8) * H
    punkte = [(x, y)]
    while y < ziel:
        y += rng.uniform(0.012, 0.035) * H
        x += rng.normal(0, 0.015) * W
        punkte.append((x, y))
    linien = [(np.array(punkte), 2.2)]
    for _ in range(rng.integers(1, 4)):
        start = punkte[int(rng.integers(1, max(2, len(punkte) - 2)))]
        bx, by = start
        richtung = rng.choice([-1, 1])
        zweig = [start]
        for _ in range(rng.integers(3, 9)):
            by += rng.uniform(0.01, 0.03) * H
            bx += richtung * rng.uniform(0.005, 0.025) * W
            zweig.append((bx, by))
        linien.append((np.array(zweig), 1.2))
    glanz = np.zeros((H, W), np.float32)
    kern = np.zeros((H, W), np.float32)
    for pts, dicke in linien:
        p = (pts * 16).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(glanz, [p], False, 1.0, max(1, int(14 * sk * dicke / 2.2)), cv2.LINE_AA, 4)
        cv2.polylines(kern, [p], False, 1.0, max(1, int(round(dicke * sk))), cv2.LINE_AA, 4)
    glanz = cv2.GaussianBlur(glanz, (0, 0), 18 * sk)
    farbe = hex_farbe("#d8e4ff")
    bild = (glanz[..., None] * 0.6 + kern[..., None]) * farbe * 255.0
    return np.clip(bild, 0, 255).astype(np.uint8)


class Regenstreifen:
    """Fallende Regenstriche. Jeder Tropfen fällt eine ganze Zahl von Malen pro Loop,
    dadurch ist der Loop nahtlos."""

    def __init__(self, W, H, L, rng, dichte, wind, farbe, helligkeit=1.0):
        self.W, self.H, self.L = W, H, L
        sk = min(W, H) / 1080.0
        n = int(dichte * 450 * (W * H) / (1920 * 1080))
        tiefe = rng.random(n) ** 1.5                     # 0 = fern, 1 = nah
        self.laenge = (0.025 + 0.05 * tiefe) * H
        wunsch = (0.9 + 1.3 * tiefe) * H                 # Pixel pro Sekunde
        self.weg = H + self.laenge + 20 * sk
        sek = L / FPS
        zyklen = np.maximum(1, np.round(wunsch * sek / self.weg))
        self.v = zyklen * self.weg / sek
        self.y0 = rng.uniform(0, self.weg)
        self.wind = wind
        rand = abs(wind) * H
        self.x0 = rng.uniform(-rand, W + rand, n)
        stufe = np.minimum(4, (tiefe * 5).astype(int))
        self.gruppen = []
        for s in range(5):
            idx = np.nonzero(stufe == s)[0]
            if idx.size:
                hell = (35 + 30 * s) * helligkeit
                dicke = max(1, int(round((1 if s < 3 else 2) * sk)))
                self.gruppen.append((idx, farbe * hell, dicke))

    def zeichne(self, i, verstaerkung=1.0):
        t = (i % self.L) / FPS
        y = (self.y0 + self.v * t) % self.weg - self.laenge
        x = self.x0 + self.wind * y
        p1 = np.stack([x, y], 1)
        p2 = np.stack([x + self.wind * self.laenge, y + self.laenge], 1)
        pts = (np.stack([p1, p2], 1) * 16).astype(np.int32)
        ebene = np.zeros((self.H, self.W, 3), np.uint8)
        for idx, farbe, dicke in self.gruppen:
            f = tuple(float(min(255.0, c * verstaerkung)) for c in farbe)
            cv2.polylines(ebene, list(pts[idx]), False, f, dicke, cv2.LINE_AA, 4)
        return ebene


class Fensterregen:
    """Regentropfen auf einer Fensterscheibe.

    Der Hintergrund erscheint unscharf – man schaut auf die Scheibe. Jeder Tropfen wirkt
    wie eine kleine Linse und zeigt den Hintergrund scharf, verkleinert und auf dem Kopf.
    Kleine Perlen haften still, neue Tropfen treffen auf, größere Tropfen laufen ruckartig
    nach unten und hinterlassen eine Spur. Alles wiederholt sich nahtlos nach L Bildern.
    """

    LINSE = 2.5          # wie stark ein Tropfen das Bild verkleinert (umgedreht)

    def __init__(self, W, H, L, rng, staerke=1.0):
        self.W, self.H, self.L = W, H, L
        sk = min(W, H) / 1080.0
        fl = W * H / (1920 * 1080)
        self.vorlagen = {}
        self._schwarz = self._weiss = None
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        self.gx, self.gy = xx, yy
        # 1) Ruhende Perlen – einmal vorberechnet (Ebenen: Deckung, Versatz x/y, Schattierung, Glanz)
        self.ruhe = [np.zeros((H, W), np.float32) for _ in range(5)]
        for _ in range(int(900 * staerke * fl)):
            self._stempel(self.ruhe, rng.uniform(0, W), rng.uniform(0, H), rng.uniform(1.0, 3.2) * sk,
                          rng.uniform(0.8, 1.0))
        for _ in range(int(170 * staerke * fl)):
            self._stempel(self.ruhe, rng.uniform(0, W), rng.uniform(0, H), rng.uniform(3.2, 8.5) * sk,
                          rng.uniform(0.8, 1.0))
        for _ in range(int(40 * staerke * fl)):          # einige dicke Tropfen, leicht länglich
            self._stempel(self.ruhe, rng.uniform(0, W), rng.uniform(0, H), rng.uniform(8.5, 16.0) * sk,
                          rng.uniform(0.75, 0.95))
        # 2) Neu auftreffende Tropfen: erscheinen, bleiben eine Weile, verschwinden
        n = int(110 * staerke * fl)
        self.neu = np.stack([rng.uniform(0, W, n), rng.uniform(0, H, n), rng.uniform(2.0, 7.0, n) * sk,
                             rng.uniform(0.8, 1.0, n), rng.random(n), rng.uniform(0.15, 0.5, n)], 1)
        # 3) Laufende Tropfen mit Spur
        self.rand = 30 * sk
        self.weg = H + 2 * self.rand
        self.laeufer = []
        pp = np.linspace(0.0, 1.0, 4001)
        for _ in range(max(2, int(round(rng.uniform(5, 9) * staerke * fl)))):
            lf = dict(x0=rng.uniform(0.03, 0.97) * W, y0=rng.uniform(0, self.weg), r=rng.uniform(10, 18) * sk,
                      zyk=int(rng.integers(1, 3)), a=rng.uniform(0.6, 0.95), j=int(rng.integers(1, 4)),
                      phi=rng.uniform(0, TAU), wa=rng.uniform(1, 4) * sk, wq=int(rng.integers(2, 6)),
                      wphi=rng.uniform(0, TAU), spur=rng.uniform(0.12, 0.2))
            prog = self._fortschritt(lf, pp)
            spur_tropfen = []
            for c in range(lf["zyk"]):
                for f in rng.random(int(rng.integers(8, 15))):
                    p_vorbei = float(np.interp((c + f) / lf["zyk"], prog, pp))
                    x, y = self._position(lf, p_vorbei)
                    spur_tropfen.append((x, y, rng.uniform(1.5, 3.5) * sk, p_vorbei, rng.uniform(0.15, 0.4)))
            lf["spur_tropfen"] = spur_tropfen
            self.laeufer.append(lf)

    @staticmethod
    def _fortschritt(lf, p):
        """Ruckartiges Laufen: mal schnell, mal fast stehend (nimmt nie ab, endet bei 1)."""
        k = TAU * lf["j"]
        return p + lf["a"] * (np.sin(k * p + lf["phi"]) - math.sin(lf["phi"])) / k

    def _position(self, lf, p, roh=False):
        y_roh = lf["y0"] + lf["zyk"] * self.weg * self._fortschritt(lf, p)
        x = lf["x0"] + lf["wa"] * np.sin(TAU * lf["wq"] * p + lf["wphi"])
        if roh:
            return x, y_roh
        return x, y_roh % self.weg - self.rand

    def _vorlage(self, r, asp):
        """Bausteine eines Tropfens (werden je Größe nur einmal berechnet)."""
        key = (round(r * 2) / 2, round(asp * 10) / 10)
        v = self.vorlagen.get(key)
        if v is None:
            ry = max(0.5, key[0])
            rx = max(0.5, ry * key[1])
            hw, hh = int(math.ceil(rx)) + 2, int(math.ceil(ry)) + 2
            yy, xx = np.mgrid[-hh:hh + 1, -hw:hw + 1].astype(np.float32)
            u, w = xx / rx, yy / ry
            d = np.sqrt(u * u + w * w)
            a = np.clip((1.0 - d) * min(rx, ry) + 0.5, 0.0, 1.0)
            hoehe = np.sqrt(np.clip(1.0 - d * d, 0.0, 1.0))
            innen = a > 0
            ox = -(1.0 + self.LINSE) * xx * innen
            oy = -(1.0 + self.LINSE) * yy * innen
            s = (0.92 + 0.18 * hoehe) * (1.0 - 0.6 * np.clip(d, 0, 1) ** 4)
            glanz = (70 * np.exp(-((u + 0.35) ** 2 + (w + 0.42) ** 2) / (2 * 0.13 ** 2))
                     + 22 * np.exp(-(u ** 2 + (w - 0.72) ** 2) / (2 * 0.16 ** 2))) * min(1.0, ry / 4.0)
            v = (a, ox.astype(np.float32), oy.astype(np.float32), s.astype(np.float32), glanz.astype(np.float32))
            self.vorlagen[key] = v
        return v

    def _stempel(self, ebenen, x, y, r, asp, f=1.0):
        a, ox, oy, s, gl = self._vorlage(r, asp)
        h, w = a.shape
        x0, y0 = int(round(x)) - w // 2, int(round(y)) - h // 2
        x1, y1 = x0 + w, y0 + h
        if x1 <= 0 or y1 <= 0 or x0 >= self.W or y0 >= self.H:
            return
        ziel = (slice(max(0, y0), min(self.H, y1)), slice(max(0, x0), min(self.W, x1)))
        quelle = (slice(max(0, -y0), h - max(0, y1 - self.H)), slice(max(0, -x0), w - max(0, x1 - self.W)))
        an = a[quelle] * f
        A = ebenen[0][ziel]
        m = an > A
        if not m.any():
            return
        A[m] = an[m]
        for e, q in ((1, ox), (2, oy), (3, s), (4, gl)):
            ebenen[e][ziel][m] = q[quelle][m]

    def _unscharf(self, bild):
        klein = cv2.resize(bild, (max(8, self.W // 4), max(8, self.H // 4)), interpolation=cv2.INTER_AREA)
        klein = cv2.GaussianBlur(klein, (0, 0), 1.7)
        gross = cv2.resize(klein, (self.W, self.H), interpolation=cv2.INTER_LINEAR)
        return cv2.convertScaleAbs(gross, alpha=0.9, beta=14.0)     # leicht beschlagene Scheibe

    def anwenden(self, bild, i):
        p = (i % self.L) / self.L
        klar = np.zeros((self.H, self.W), np.float32)    # vom Tropfen freigewischte Spur
        koepfe = []
        for lf in self.laeufer:
            d = np.linspace(0.0, lf["spur"], 24)
            xs, ys = self._position(lf, p - d, roh=True)
            yw = ys % self.weg - self.rand
            dicke = max(1, int(1.3 * lf["r"]))
            for k in range(len(d) - 1, 0, -1):          # von alt nach neu
                if abs(yw[k] - yw[k - 1]) > self.weg / 2:
                    continue                             # Sprung beim Neubeginn oben
                wert = 0.9 * (1.0 - d[k] / lf["spur"])
                cv2.line(klar, (int(xs[k]), int(yw[k])), (int(xs[k - 1]), int(yw[k - 1])), float(wert), dicke)
            koepfe.append((float(xs[0]), float(yw[0]), lf["r"]))
        frei = 1.0 - klar
        ebenen = [self.ruhe[0] * frei, self.ruhe[1].copy(), self.ruhe[2].copy(), self.ruhe[3].copy(),
                  self.ruhe[4] * frei]
        alter = (p - self.neu[:, 4]) % 1.0
        for (x, y, r, asp, _, dauer), al in zip(self.neu, alter):
            if al < dauer:
                wachsen = min(1.0, al * self.L / 3.0)
                self._stempel(ebenen, x, y, r * (0.6 + 0.4 * wachsen), asp, wachsen * min(1.0, (dauer - al) / 0.05))
        for lf in self.laeufer:
            for x, y, r, p_vorbei, dauer in lf["spur_tropfen"]:
                al = (p - p_vorbei) % 1.0
                if al < dauer:
                    self._stempel(ebenen, x, y, r, 0.9, min(1.0, (dauer - al) / 0.05))
        for x, y, r in koepfe:                           # Tropfen in Tropfenform: unten breit
            self._stempel(ebenen, x, y - 0.9 * r, 0.55 * r, 0.8)
            self._stempel(ebenen, x, y, r, 0.78)
        # Zusammensetzen (blendLinear mischt zwei Bilder Pixel für Pixel – schnell)
        if self._schwarz is None:
            self._schwarz = np.zeros_like(bild)
            self._weiss = np.full_like(bild, 255)
        hinten = self._unscharf(bild)
        if klar.max() > 0:                               # in der Spur ist die Scheibe etwas klarer
            klar = cv2.GaussianBlur(klar, (0, 0), 2.5) * 0.22
            hinten = cv2.blendLinear(bild, hinten, klar, 1.0 - klar)
        linse = cv2.remap(bild, self.gx + ebenen[1], self.gy + ebenen[2], cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REFLECT)
        linse = cv2.blendLinear(linse, self._schwarz, ebenen[3], 1.0 - ebenen[3])     # Schattierung
        glanz = np.minimum(ebenen[4] * (1.0 / 255.0), 1.0)
        linse = cv2.blendLinear(self._weiss, linse, glanz, 1.0 - glanz)              # Lichtreflex
        return cv2.blendLinear(linse, hinten, ebenen[0], 1.0 - ebenen[0])


class Schneefall:
    """Fallender Schnee in drei Tiefen: winzige ferne, mittlere und große unscharfe nahe Flocken."""

    def __init__(self, W, H, L, rng, staerke=1.0):
        self.W, self.H, self.L = W, H, L
        sk = min(W, H) / 1080.0
        fl = W * H / (1920 * 1080)
        self.wind = rng.uniform(-0.3, 0.3)
        self.schichten = []
        for anz, rmin, rmax, zmin, zmax, amin, amax, weich in (
                (650, 1.2, 2.2, 1, 1, 0.4, 0.7, False),
                (230, 2.2, 4.0, 1, 2, 0.6, 0.9, False),
                (32, 8.0, 18.0, 2, 3, 0.3, 0.55, True)):
            n = int(anz * staerke * fl)
            rand = rmax * sk + 10
            weg = H + 2 * rand
            seite = abs(self.wind) * weg
            self.schichten.append(dict(
                x0=rng.uniform(-seite, W + seite, n), y0=rng.uniform(0, weg, n),
                r=rng.uniform(rmin, rmax, n) * sk, a=rng.uniform(amin, amax, n),
                zyk=rng.integers(zmin, zmax + 1, n), sa=rng.uniform(4, 25, n) * sk,
                sq=rng.integers(1, 4, n), sphi=rng.uniform(0, TAU, n), rand=rand, weg=weg, weich=weich))
        self.farbe = np.array([244, 248, 255], np.float32)
        self.sk = sk

    def anwenden(self, bild, i):
        p = (i % self.L) / self.L
        alpha = np.zeros((self.H, self.W), np.float32)
        klein = None
        for s in self.schichten:
            y = (s["y0"] + s["zyk"] * s["weg"] * p) % s["weg"] - s["rand"]
            x = s["x0"] + self.wind * y + s["sa"] * np.sin(TAU * s["sq"] * p + s["sphi"])
            if s["weich"]:   # nahe Flocken: unscharf (auf kleinem Bild zeichnen und weichzeichnen)
                if klein is None:
                    klein = np.zeros((max(8, self.H // 4), max(8, self.W // 4)), np.float32)
                for xi, yi, ri, ai in zip(x / 4, y / 4, s["r"] / 4, s["a"]):
                    cv2.circle(klein, (int(xi * 16), int(yi * 16)), max(8, int(ri * 16)), float(ai), -1, cv2.LINE_AA, 4)
            else:
                for xi, yi, ri, ai in zip(x, y, s["r"], s["a"]):
                    cv2.circle(alpha, (int(xi * 16), int(yi * 16)), max(8, int(ri * 16)), float(ai), -1, cv2.LINE_AA, 4)
        alpha = cv2.GaussianBlur(alpha, (0, 0), 0.7 * self.sk)
        if klein is not None:
            klein = cv2.GaussianBlur(klein, (0, 0), 1.5 * self.sk)
            alpha += cv2.resize(klein, (self.W, self.H), interpolation=cv2.INTER_LINEAR)
        np.clip(alpha, 0, 1, out=alpha)
        out = bild.astype(np.float32)
        out += (self.farbe - out) * alpha[..., None]
        return np.clip(out, 0, 255).astype(np.uint8)


class RegenEffekt:
    """Fallende Regenstriche über dem Bild."""

    def __init__(self, W, H, L, rng, staerke=1.0):
        self.streifen = Regenstreifen(W, H, L, rng, rng.uniform(0.4, 0.7) * staerke, rng.uniform(-0.1, 0.1),
                                      hex_farbe("#d0dae6"), 0.7)

    def anwenden(self, bild, i):
        return cv2.add(bild, self.streifen.zeichne(i))


EFFEKTE = {"fenster": (Fensterregen, "hinter einer verregneten Fensterscheibe"),
           "schnee": (Schneefall, "mit Schneefall"),
           "regen": (RegenEffekt, "mit fallendem Regen")}


class Hintergrund:
    """Grundgerüst: liefert Bild Nummer i eines nahtlosen Loops mit L Bildern."""

    beschreibung = "Hintergrund"
    blitz_eingebaut = False
    effekt = None

    def __init__(self, W, H, sekunden, rng):
        self.W, self.H = W, H
        self.L = max(1, int(round(sekunden * FPS)))
        self.rng = rng
        self.blitze = None
        self._dither = None

    def bild(self, i):
        out = self._bild(i)
        if self.effekt is not None:
            out = self.effekt.anwenden(out, i)
        if self.blitze is not None and not self.blitz_eingebaut:
            f = self.blitze.helligkeit(i)
            if f > 0.003:
                out = cv2.convertScaleAbs(out, alpha=1.0 + 0.8 * f, beta=35.0 * f)
        return out

    def _bild(self, i):
        raise NotImplementedError

    def _zu_uint8(self, gross):
        """Gleitkomma-Bild (0..1) in 8 Bit umwandeln, mit leichtem Rauschen gegen Farbstufen."""
        if self._dither is None:
            r = np.random.default_rng(7)
            self._dither = (r.random((self.H, self.W, 1), np.float32) - 0.5) * 1.5
        x = gross * 255.0
        x += self._dither
        np.clip(x, 0, 255, out=x)
        return x.astype(np.uint8)

    def schliessen(self):
        pass


class RegenSzene(Hintergrund):
    """Regen (oder Gewitter) vor unscharfen Lichtern, mit Nebel."""

    PALETTEN = [
        dict(name="Stadt bei Nacht", oben="#0b1220", unten="#1c2a3a", nebel="#5d7086",
             lichter=["#ffb35c", "#ff8a3d", "#ffd27a", "#7fb4ff"], regen="#b8c8dc"),
        dict(name="Wald", oben="#0b1411", unten="#1f2e27", nebel="#6f8a7c",
             lichter=["#e8c37a", "#a8d08d", "#f2dca0"], regen="#c2d2c8"),
        dict(name="Dämmerung", oben="#1a1426", unten="#3a2a3e", nebel="#8a7088",
             lichter=["#ff9e6b", "#ffc48a", "#c58cff"], regen="#d0c4d8"),
        dict(name="Blaue Stunde", oben="#0a1830", unten="#22406a", nebel="#7a9cc4",
             lichter=["#ffe0a0", "#9fd0ff", "#ffc070"], regen="#c8dcf0"),
    ]

    def __init__(self, W, H, sekunden, rng, gewitter=False):
        super().__init__(W, H, sekunden, rng)
        self.gewitter = gewitter
        self.blitz_eingebaut = gewitter
        pal = self.PALETTEN[int(rng.integers(len(self.PALETTEN)))]
        self.beschreibung = ("Gewitter" if gewitter else "Regen") + " – " + pal["name"]
        w, h = max(16, W // 4), max(16, H // 4)
        self.w, self.h = w, h
        dunkel = 0.7 if gewitter else 1.0
        self.grund = verlauf(h, w, hex_farbe(pal["oben"]) * dunkel, hex_farbe(pal["unten"]) * dunkel)
        # Nebel: zwei Texturen, die sich langsam bewegen und ineinander übergehen
        self.nebel = [periodisches_feld(rng, h, w, 2.0) for _ in range(2)]
        y = np.linspace(0, 1, h, dtype=np.float32)[:, None, None]
        self.nebel_farbe = ((0.25 + 0.75 * y ** 1.5) * hex_farbe(pal["nebel"])
                            * rng.uniform(0.10, 0.22) * dunkel).astype(np.float32)
        self.nebel_weg = rng.uniform(0.02, 0.05) * w
        # Unscharfe Lichter (Bokeh) in drei Gruppen, die leicht funkeln
        anzahl = int(rng.integers(8, 18) if gewitter else rng.integers(14, 36))
        self.lichter = np.zeros((3, h, w, 3), np.float32)
        basis = min(w, h)
        for _ in range(anzahl):
            g = int(rng.integers(3))
            x, yy = rng.uniform(0, w), h * rng.uniform(0.3, 1.0) ** 0.7
            groesse = rng.random() ** 1.8                     # mehr kleine als große Lichter
            r = (0.012 + 0.10 * groesse) * basis
            weich = rng.uniform(0.06, 0.45)                   # Unschärfe im Verhältnis zum Radius
            farbe = (hex_farbe(str(rng.choice(pal["lichter"]))) * rng.uniform(0.12, 0.45)
                     * (1.0 - 0.45 * groesse) * (0.6 if gewitter else 1.0))
            ebene = np.zeros((h, w, 3), np.float32)
            mitte, rr = (int(x * 16), int(yy * 16)), max(16, int(r * 16))
            cv2.circle(ebene, mitte, rr, (farbe * 0.8).tolist(), -1, cv2.LINE_AA, 4)
            cv2.circle(ebene, mitte, rr, (farbe * 1.15).tolist(), max(1, int(r * 0.12)), cv2.LINE_AA, 4)
            self.lichter[g] += cv2.GaussianBlur(ebene, (0, 0), max(0.6, weich * r))
        self.funkel = rng.uniform(0, TAU, 3)
        if gewitter:
            self.wolken = periodisches_feld(rng, h, w, 1.6)
            self.wolken_maske = np.clip(1.0 - y[..., 0] / 0.55, 0, 1) ** 1.2
            self.wolken_farbe = hex_farbe("#2e3546")
            self.blitz_farbe = hex_farbe("#c9d6ff")
            self.blitze = Blitze(self.L, rng, W, H)
        self.vig = vignette(h, w, 0.45)
        dichte = rng.uniform(0.6, 1.0) * (1.4 if gewitter else 1.0)
        wind = rng.uniform(-0.25, 0.25) if gewitter else rng.uniform(-0.12, 0.12)
        self.regen = Regenstreifen(W, H, self.L, rng, dichte, wind, hex_farbe(pal["regen"]),
                                   0.8 if gewitter else 1.0)

    def _bild(self, i):
        p = (i % self.L) / self.L
        w2 = TAU * p
        k = self.grund.copy()
        a = 0.5 - 0.5 * math.cos(w2)
        n1 = verschieben(self.nebel[0], self.nebel_weg * math.sin(w2), 0.3 * self.nebel_weg * math.sin(w2 + 1.0))
        n2 = verschieben(self.nebel[1], -self.nebel_weg * math.sin(w2 + 0.7), 0.0)
        k += (n1 * (1 - a) + n2 * a)[..., None] * self.nebel_farbe
        for j in range(3):
            k += self.lichter[j] * (1.0 + 0.25 * math.sin(w2 * (j + 1) + self.funkel[j]))
        f = 0.0
        if self.gewitter:
            wv = verschieben(self.wolken, p * self.w, 0.0)          # eine Kachel pro Loop
            dichte = (_sanft(wv * 1.6 - 0.35) * self.wolken_maske)[..., None]
            k = k * (1 - 0.75 * dichte) + self.wolken_farbe * dichte * 0.75
            f = self.blitze.helligkeit(i)
            if f > 0.003:
                k += f * (0.10 + 0.8 * dichte * wv[..., None]) * self.blitz_farbe
        k *= self.vig
        gross = cv2.resize(k, (self.W, self.H), interpolation=cv2.INTER_LINEAR)
        out = self._zu_uint8(gross)
        cv2.add(out, self.regen.zeichne(i, 1.0 + 1.5 * f), dst=out)
        if self.gewitter:
            for strahl, s in self.blitze.strahlen(i):
                cv2.add(out, (strahl * s).astype(np.uint8), dst=out)
        return out


class RauschSzene(Hintergrund):
    """Ruhig fließende Farbflächen – passend zu weißem Rauschen."""

    PALETTEN = [
        ("Nachtblau", ["#070b1c", "#1d2f6f", "#3a5ba0", "#6a8fd8"]),
        ("Polarlicht", ["#04100f", "#0f4c5c", "#2a9d8f", "#8fd3c8"]),
        ("Violett", ["#0e0818", "#3b1f5c", "#6b3fa0", "#b48ad8"]),
        ("Bernstein", ["#110a05", "#4a2a12", "#8a5a2b", "#d9a066"]),
        ("Grau", ["#0b0c0f", "#2a2d34", "#4a4f5a", "#8a90a0"]),
    ]

    def __init__(self, W, H, sekunden, rng):
        super().__init__(W, H, sekunden, rng)
        name, farben = self.PALETTEN[int(rng.integers(len(self.PALETTEN)))]
        self.beschreibung = "Fließende Farben – " + name
        w, h = max(16, W // 8), max(16, H // 8)
        c = [hex_farbe(x) for x in farben]
        self.grund = verlauf(h, w, c[0], c[0] * 0.6 + c[1] * 0.25)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        self.xx, self.yy = xx, yy
        basis = min(w, h)
        self.flecken = []
        for _ in range(int(rng.integers(4, 8))):
            self.flecken.append(dict(
                c=(rng.uniform(0.15, 0.85) * w, rng.uniform(0.15, 0.85) * h),
                A=(rng.uniform(0.1, 0.3) * w, rng.uniform(0.1, 0.3) * h),
                f=(int(rng.integers(1, 3)), int(rng.integers(1, 3))),
                phi=rng.uniform(0, TAU, 2),
                sigma=rng.uniform(0.18, 0.4) * basis,
                farbe=c[int(rng.integers(1, 4))] * rng.uniform(0.12, 0.3)))
        self.textur = [periodisches_feld(rng, h, w, 1.8) for _ in range(2)]
        self.vig = vignette(h, w, 0.5)
        self.sterne = None
        if rng.random() < 0.5:
            anz = int(120 * W * H / (1920 * 1080))
            self.sterne = (rng.uniform(0, W, anz), rng.uniform(0, H, anz),
                           rng.uniform(0.15, 0.6, anz), rng.integers(1, 4, anz), rng.uniform(0, TAU, anz))
            self.beschreibung += " mit Sternen"

    def _bild(self, i):
        p = (i % self.L) / self.L
        w2 = TAU * p
        k = self.grund.copy()
        for fl in self.flecken:
            cx = fl["c"][0] + fl["A"][0] * math.sin(fl["f"][0] * w2 + fl["phi"][0])
            cy = fl["c"][1] + fl["A"][1] * math.sin(fl["f"][1] * w2 + fl["phi"][1])
            g = np.exp(-((self.xx - cx) ** 2 + (self.yy - cy) ** 2) / (2 * fl["sigma"] ** 2))
            k += g[..., None] * fl["farbe"]
        a = 0.5 - 0.5 * math.cos(w2)
        tex = self.textur[0] * (1 - a) + self.textur[1] * a
        k *= (0.75 + 0.5 * tex)[..., None]
        k = 1.0 - np.exp(-k)
        k *= self.vig
        gross = cv2.resize(k, (self.W, self.H), interpolation=cv2.INTER_CUBIC)
        out = self._zu_uint8(gross)
        if self.sterne is not None:   # Sterne werden aufaddiert (nicht übermalt)
            sx, sy, sh, sf, sp = self.sterne
            hell = sh * (0.55 + 0.45 * np.sin(sf * w2 + sp)) * 255
            ebene = np.zeros_like(out)
            for x, y, b in zip(sx, sy, hell):
                cv2.circle(ebene, (int(x * 16), int(y * 16)), 18, (float(b), float(b), float(b) * 0.95), -1, cv2.LINE_AA, 4)
            cv2.add(out, ebene, dst=out)
        return out


class KlangschalenSzene(Hintergrund):
    """Warmes, atmendes Licht mit sanften Klangwellen und schwebenden Funken."""

    PALETTEN = [
        dict(name="Gold", oben="#0c0705", unten="#2a160b", glanz="#ffb35a", ring="#ffd9a0", funken="#ffe8c0"),
        dict(name="Rosé", oben="#0d0609", unten="#2e1220", glanz="#ff8fab", ring="#ffc6d3", funken="#ffe0e8"),
        dict(name="Türkis", oben="#03090c", unten="#0b2a33", glanz="#4fd1c5", ring="#a6f0e6", funken="#d8fff9"),
        dict(name="Lavendel", oben="#07060f", unten="#1f1838", glanz="#a990ff", ring="#d5c9ff", funken="#efeaff"),
        dict(name="Waldgrün", oben="#040a06", unten="#14301e", glanz="#9ad48a", ring="#d2f0c0", funken="#f0ffe0"),
    ]

    def __init__(self, W, H, sekunden, rng):
        super().__init__(W, H, sekunden, rng)
        pal = self.PALETTEN[int(rng.integers(len(self.PALETTEN)))]
        self.beschreibung = "Atmendes Licht – " + pal["name"]
        w, h = max(16, W // 2), max(16, H // 2)
        self.w, self.h = w, h
        self.cx, self.cy = w / 2, h * (0.5 if W >= H else 0.45)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        self.d = np.sqrt((xx - self.cx) ** 2 + (yy - self.cy) ** 2)
        dn = np.clip(self.d / (0.75 * math.hypot(w, h) / 2), 0, 1)[..., None]
        self.grund = (hex_farbe(pal["unten"]) * (1 - dn) + hex_farbe(pal["oben"]) * dn).astype(np.float32)
        self.glanz = hex_farbe(pal["glanz"])
        self.ring_farbe = hex_farbe(pal["ring"])
        self.funken_farbe = hex_farbe(pal["funken"])
        basis = min(w, h)
        self.r0 = basis * rng.uniform(0.10, 0.16)
        self.atem = int(rng.integers(2, 4))          # Atemzüge pro Loop
        self.ring_zyklen = int(rng.integers(2, 4))
        self.ring_anzahl = int(rng.integers(3, 6))
        self.r_max = 0.8 * math.hypot(w, h) / 2
        self.ring_dicke = max(1, int(round(2 * basis / 540)))
        anz = int(rng.integers(40, 90))
        self.funken = (rng.uniform(0, w, anz), rng.uniform(0, h, anz),
                       rng.uniform(5, 25, anz) * basis / 540, rng.uniform(5, 25, anz) * basis / 540,
                       rng.integers(1, 3, anz), rng.integers(1, 3, anz), rng.uniform(0, TAU, (anz, 3)),
                       rng.integers(1, 4, anz), rng.uniform(0.8, 2.2, anz) * basis / 540)
        self.vig = vignette(h, w, 0.5)

    def _bild(self, i):
        p = (i % self.L) / self.L
        w2 = TAU * p
        atem = 0.5 - 0.5 * math.cos(self.atem * w2)
        k = self.grund.copy()
        r = self.r0 * (0.85 + 0.35 * atem)
        glow = (np.exp(-(self.d / r) ** 2) * (0.30 + 0.40 * atem)
                + 0.22 * np.exp(-(self.d / (3.2 * r)) ** 2) * (0.6 + 0.4 * atem))
        k += glow[..., None] * self.glanz
        ebene = np.zeros((self.h, self.w), np.float32)
        for j in range(self.ring_anzahl):
            alter = (p * self.ring_zyklen + j / self.ring_anzahl) % 1.0
            radius = r * 1.3 + alter * (self.r_max - r * 1.3)
            staerke = math.sin(math.pi * alter) ** 2 * (1 - alter) * 0.5
            cv2.circle(ebene, (int(self.cx * 16), int(self.cy * 16)), int(radius * 16),
                       float(staerke), self.ring_dicke, cv2.LINE_AA, 4)
        ebene = cv2.GaussianBlur(ebene, (0, 0), 2.0)
        k += ebene[..., None] * self.ring_farbe
        fx, fy, ax, ay, kx, ky, ph, kh, gr = self.funken
        funken = np.zeros((self.h, self.w), np.float32)
        x = fx + ax * np.sin(kx * w2 + ph[:, 0])
        y = fy + ay * np.sin(ky * w2 + ph[:, 1])
        hell = 0.5 + 0.5 * np.sin(kh * w2 + ph[:, 2])
        for xi, yi, hi, gi in zip(x, y, hell, gr):
            cv2.circle(funken, (int(xi * 16), int(yi * 16)), int(gi * 16), float(hi * 0.5), -1, cv2.LINE_AA, 4)
        funken = cv2.GaussianBlur(funken, (0, 0), 1.2)
        k += funken[..., None] * self.funken_farbe
        k *= self.vig
        gross = cv2.resize(k, (self.W, self.H), interpolation=cv2.INTER_CUBIC)
        return self._zu_uint8(gross)


class BildSzene(Hintergrund):
    """Eigenes Foto mit sanfter, atmender Zoom-Bewegung (Ken-Burns-Effekt)."""

    RAND = 1.08

    def __init__(self, W, H, sekunden, rng, pfad, klang):
        super().__init__(W, H, sekunden, rng)
        try:
            img = ImageOps.exif_transpose(Image.open(pfad)).convert("RGB")
        except Exception as e:
            raise RuntimeError(f"Bild konnte nicht geladen werden: {pfad} ({e})")
        tw, th = int(W * self.RAND), int(H * self.RAND)
        img = ImageOps.fit(img, (tw, th), Image.LANCZOS)
        self.src = np.asarray(img)
        self.tw, self.th = tw, th
        self.zoom = rng.uniform(0.015, 0.035)
        spiel = (self.RAND - 1.0) / 2.0 * 0.6
        self.ax, self.ay = rng.uniform(-1, 1) * spiel * W, rng.uniform(-1, 1) * spiel * H
        self.phi = rng.uniform(0, TAU)
        self.beschreibung = f"Eigenes Bild ({Path(pfad).name}) mit sanftem Zoom"
        if klang == "gewitter":
            self.blitze = Blitze(self.L, rng)

    def _bild(self, i):
        p = (i % self.L) / self.L
        w2 = TAU * p
        s = 1.0 + self.zoom * (0.5 - 0.5 * math.cos(w2))
        dx = self.ax * math.sin(w2)
        dy = self.ay * math.sin(w2 + self.phi)
        cx, cy = self.tw / 2 + dx, self.th / 2 + dy
        M = np.array([[s, 0, self.W / 2 - s * cx], [0, s, self.H / 2 - s * cy]], np.float32)
        return cv2.warpAffine(self.src, M, (self.W, self.H), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_REFLECT)


class VideoSzene(Hintergrund):
    """Eigener Video-Clip, der nahtlos wiederholt wird (Ende und Anfang werden überblendet)."""

    def __init__(self, W, H, rng, pfad, tmp, klang):
        self.W, self.H = W, H
        self.rng = rng
        self.blitze = None
        self._dither = None
        pfad = Path(pfad)
        if not pfad.exists():
            raise RuntimeError(f"Loop-Datei nicht gefunden: {pfad}")
        dauer = _video_dauer(pfad)
        if dauer is None:
            raise RuntimeError(f"Loop-Datei kann nicht gelesen werden: {pfad}")
        dauer = min(dauer, LOOP_VIDEO_MAX)
        X = max(1, min(FPS, int(dauer * FPS) // 4))   # Überblendung (max. 1 Sekunde)
        self.quelle = Path(tmp) / "loop_quelle.mp4"
        groesse = W * H * 3
        dec = subprocess.Popen(
            ["ffmpeg", "-v", "error", "-i", str(pfad), "-t", str(LOOP_VIDEO_MAX), "-an",
             "-vf", f"fps={FPS},scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H},format=rgb24",
             "-f", "rawvideo", "-"], stdout=subprocess.PIPE)
        enc = subprocess.Popen(_x264_befehl(self.quelle, W, H, crf=12, preset="veryfast", obergrenze=False),
                               stdin=subprocess.PIPE)
        kopf, schlange, n = [], deque(), 0
        while True:
            daten = dec.stdout.read(groesse)
            if len(daten) < groesse:
                break
            bild = np.frombuffer(daten, np.uint8).reshape(H, W, 3)
            if len(kopf) < X:
                kopf.append(bild)
                continue
            schlange.append(bild)
            if len(schlange) > X:
                enc.stdin.write(schlange.popleft().tobytes())
                n += 1
        dec.wait()
        if len(schlange) < X:
            enc.stdin.close()
            enc.wait()
            raise RuntimeError("Loop-Video ist zu kurz (mindestens 3 Sekunden).")
        for j in range(X):
            a = (j + 0.5) / X
            mix = schlange[j].astype(np.float32) * (1 - a) + kopf[j].astype(np.float32) * a
            enc.stdin.write(np.clip(mix + 0.5, 0, 255).astype(np.uint8).tobytes())
            n += 1
        enc.stdin.close()
        if enc.wait() != 0:
            raise RuntimeError("Loop-Video konnte nicht vorbereitet werden.")
        self.L = n
        self.groesse = groesse
        self.leser, self.pos = None, None
        self.beschreibung = f"Eigener Loop ({pfad.name}, {n / FPS:.1f} s)"
        if klang == "gewitter":
            self.blitze = Blitze(self.L, rng)

    def _oeffnen(self):
        self.schliessen()
        self.leser = subprocess.Popen(["ffmpeg", "-v", "error", "-i", str(self.quelle),
                                       "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                                      stdout=subprocess.PIPE)
        self.pos = 0

    def _bild(self, i):
        i %= self.L
        if self.leser is None or i < self.pos or i == 0:
            self._oeffnen()
        while True:
            daten = self.leser.stdout.read(self.groesse)
            if len(daten) < self.groesse:     # unerwartetes Ende: von vorn
                self._oeffnen()
                continue
            self.pos += 1
            if self.pos - 1 == i:
                return np.frombuffer(daten, np.uint8).reshape(self.H, self.W, 3).copy()

    def schliessen(self):
        if self.leser is not None:
            self.leser.stdout.close()
            self.leser.kill()
            self.leser.wait()
            self.leser = None


def _video_dauer(pfad):
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                        "-of", "default=nw=1:nk=1", str(pfad)], capture_output=True, text=True)
    try:
        return float(r.stdout.strip())
    except ValueError:
        return None


# --- Titel -----------------------------------------------------------------

SCHRIFTEN = [
    "/usr/share/fonts/opentype/inter/Inter-Light.otf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "C:/Windows/Fonts/segoeuil.ttf",
    "C:/Windows/Fonts/segoeui.ttf",
    "C:/Windows/Fonts/arial.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/Library/Fonts/Arial.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
]


def schrift_laden(groesse):
    for p in SCHRIFTEN:
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, groesse)
            except OSError:
                pass
    try:
        return ImageFont.load_default(groesse)
    except TypeError:
        return ImageFont.load_default()


def titel_ebene(text, W, H, faktor=1.0):
    """Titel als halbdurchsichtige Ebene (nur der benötigte Ausschnitt)."""
    text = text.replace("\\n", "\n")
    groesse = max(12, int(min(W, H) * 0.072 * faktor))
    font = schrift_laden(groesse)
    probe = ImageDraw.Draw(Image.new("L", (1, 1)))
    zeilen = []
    for absatz in text.split("\n"):
        zeile = ""
        for wort in absatz.split():
            versuch = (zeile + " " + wort).strip()
            if probe.textlength(versuch, font=font) <= 0.85 * W or not zeile:
                zeile = versuch
            else:
                zeilen.append(zeile)
                zeile = wort
        zeilen.append(zeile)
    abstand = int(groesse * 1.3)
    hoehe = abstand * len(zeilen)
    y0 = int(H * (0.5 if W >= H else 0.42) - hoehe / 2)
    schicht = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    schatten = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d1, d2 = ImageDraw.Draw(schicht), ImageDraw.Draw(schatten)
    for n, z in enumerate(zeilen):
        x = (W - probe.textlength(z, font=font)) / 2
        y = y0 + n * abstand
        # weicher dunkler Schein um die Schrift – damit sie auch auf hellem Schnee lesbar bleibt
        d2.text((x, y + groesse * 0.04), z, font=font, fill=(0, 0, 0, 150),
                stroke_width=max(1, int(groesse * 0.12)), stroke_fill=(0, 0, 0, 150))
        d1.text((x, y), z, font=font, fill=(250, 246, 238, 255))
    schatten = schatten.filter(ImageFilter.GaussianBlur(max(3, groesse * 0.22)))
    bild = Image.alpha_composite(schatten, schicht)
    a = np.asarray(bild).astype(np.float32) / 255.0
    ys, xs = np.nonzero(a[..., 3] > 0.002)
    if ys.size == 0:
        return None
    y1, y2, x1, x2 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    teil = a[y1:y2, x1:x2]
    return (y1, y2, x1, x2, teil[..., :3] * 255.0, teil[..., 3:4])


def titel_auflegen(bild, ebene, staerke):
    if ebene is None or staerke <= 0.001:
        return bild
    y1, y2, x1, x2, rgb, alpha = ebene
    a = alpha * staerke
    teil = bild[y1:y2, x1:x2].astype(np.float32)
    bild[y1:y2, x1:x2] = np.clip(teil * (1 - a) + rgb * a + 0.5, 0, 255).astype(np.uint8)
    return bild


# ===========================================================================
# VIDEO ZUSAMMENSETZEN
# ===========================================================================

def _x264_befehl(ziel, W, H, crf=20, preset="medium", obergrenze=True):
    # Obergrenze der Datenrate: 8 Mbit/s bei 1080p (YouTube-Empfehlung), sonst anteilig.
    # Sonst würden sehr detailreiche Fotos (z. B. verschneite Äste) riesige Dateien ergeben.
    mbit = 8.0 * W * H / (1920 * 1080)
    grenze = ["-maxrate", f"{mbit:.1f}M", "-bufsize", f"{2 * mbit:.1f}M"] if obergrenze else []
    return ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
            "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
            "-c:v", "libx264", "-preset", preset, "-crf", str(crf), *grenze,
            "-g", str(2 * FPS), "-keyint_min", str(2 * FPS), "-sc_threshold", "0",
            "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709",
            "-movflags", "+faststart", str(ziel)]


class Fortschritt:
    def __init__(self, text, gesamt):
        self.text, self.gesamt, self.letzt = text, max(1, gesamt), -1

    def __call__(self, n):
        p = int(100 * n / self.gesamt)
        if p != self.letzt:
            self.letzt = p
            print(f"\r      {self.text} … {p:3d} %", end="", flush=True)

    def fertig(self):
        print(f"\r      {self.text} … fertig ", flush=True)


def video_rendern(hg, T, tmp, W, H, titel, vorschau):
    """Berechnet die Bild-Abschnitte und gibt die Liste der Dateien in Reihenfolge zurück.

    Lange Videos: Intro (mit Einblendung und Titel) + Loop (beliebig oft kopiert) + Outro
    (mit Ausblendung). Der Loop wird nur einmal berechnet – das spart sehr viel Zeit.
    """
    L = hg.L
    preset = "veryfast" if vorschau else "medium"
    ein, aus = 3 * FPS, 5 * FPS
    ebene = titel_ebene(titel, W, H) if titel else None

    def effekte(bild, ig):
        f = min(_sanft(ig / ein), _sanft((T - 1 - ig) / aus))
        t = ig / FPS
        ts = 0.0
        if ebene is not None and t < 11.5:
            ts = min(_sanft((t - 1.5) / 2.0), _sanft((11.0 - t) / 2.0))
        if f >= 0.999 and ts <= 0.001:
            return bild
        b = bild.copy()
        if f < 0.999:
            b = cv2.convertScaleAbs(b, alpha=float(f))
        return titel_auflegen(b, ebene, ts * f)

    def encoder(name):
        pfad = Path(tmp) / name
        return pfad, subprocess.Popen(_x264_befehl(pfad, W, H, preset=preset), stdin=subprocess.PIPE)

    if T <= 2 * L:
        fs = Fortschritt("Bild wird berechnet", T)
        pfad, enc = encoder("teil_ganz.mp4")
        for i in range(T):
            enc.stdin.write(effekte(hg.bild(i % L), i).tobytes())
            fs(i + 1)
        enc.stdin.close()
        if enc.wait() != 0:
            raise RuntimeError("Video-Kodierung fehlgeschlagen.")
        fs.fertig()
        return [pfad]

    m = (T - L) // L - 1
    R = T - L - m * L                 # Länge des Outros: zwischen L und 2L Bildern
    start_outro = T - R
    p_intro, e_intro = encoder("teil_intro.mp4")
    p_loop, e_loop = encoder("teil_loop.mp4")
    p_outro, e_outro = encoder("teil_outro.mp4")
    fs = Fortschritt("Bild wird berechnet", R)
    for i in range(R):
        b = hg.bild(i % L)
        if i < L:
            e_loop.stdin.write(b.tobytes())
            e_intro.stdin.write(effekte(b, i).tobytes())
        e_outro.stdin.write(effekte(b, start_outro + i).tobytes())
        fs(i + 1)
    for e in (e_intro, e_loop, e_outro):
        e.stdin.close()
    if any(e.wait() != 0 for e in (e_intro, e_loop, e_outro)):
        raise RuntimeError("Video-Kodierung fehlgeschlagen.")
    fs.fertig()
    return [p_intro] + [p_loop] * m + [p_outro]


def ton_rendern(klaenge, pegel, dauer, ziel):
    gesamt = int(round(dauer * SR))
    enc = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "f32le", "-ar", str(SR), "-ac", "2",
                            "-i", "-", "-c:a", "aac", "-b:a", "192k", str(ziel)], stdin=subprocess.PIPE)
    fs = Fortschritt("Ton wird berechnet", gesamt)
    pos = 0
    for b in ton_bloecke(klaenge, pegel, gesamt):
        enc.stdin.write(np.ascontiguousarray(b.T).astype("<f4").tobytes())
        pos += b.shape[1]
        fs(pos)
    enc.stdin.close()
    if enc.wait() != 0:
        raise RuntimeError("Ton-Kodierung fehlgeschlagen.")
    fs.fertig()


def zusammensetzen(teile, ton, dauer, ziel, tmp):
    if len(teile) == 1:
        eingabe = ["-i", str(teile[0])]
    else:
        liste = Path(tmp) / "liste.txt"
        with open(liste, "w", encoding="utf-8") as f:
            for t in teile:
                f.write("file '" + Path(t).resolve().as_posix().replace("'", "'\\''") + "'\n")
        eingabe = ["-f", "concat", "-safe", "0", "-i", str(liste)]
    cmd = (["ffmpeg", "-y", "-v", "error"] + eingabe +
           ["-i", str(ton), "-map", "0:v:0", "-map", "1:a:0", "-c", "copy",
            "-t", f"{dauer:.3f}", "-movflags", "+faststart", str(ziel)])
    if subprocess.run(cmd).returncode != 0:
        raise RuntimeError("Zusammensetzen von Bild und Ton fehlgeschlagen.")


# ===========================================================================
# AUFTRAG AUSFÜHREN
# ===========================================================================

def _zeit(sek):
    sek = int(round(sek))
    h, rest = divmod(sek, 3600)
    m, s = divmod(rest, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


BILD_ENDUNGEN = (".jpg", ".jpeg", ".png", ".webp")
VIDEO_ENDUNGEN = (".mp4", ".mov", ".m4v", ".mkv", ".webm")


def _aus_ordner(pfad, endungen, seed):
    """Ist 'pfad' ein Ordner, wird per Seed eine Datei daraus gewählt (für Abwechslung)."""
    pfad = Path(pfad)
    if not pfad.is_dir():
        return str(pfad)
    dateien = sorted(d for d in pfad.iterdir() if d.suffix.lower() in endungen)
    if not dateien:
        raise ValueError(f"Im Ordner {pfad} liegen keine passenden Dateien ({', '.join(endungen)}).")
    return str(dateien[int(np.random.default_rng([seed, 7]).integers(len(dateien)))])


def video_erzeugen(auftrag, basis=Path(".")):
    klang_text = str(auftrag.get("klang", "")).lower().replace(" ", "")
    namen = [n for n in klang_text.split("+") if n]
    falsch = [n for n in namen if n not in KLAENGE]
    if not namen or falsch:
        raise ValueError(f"Unbekannter Klang '{klang_text}'. Möglich: {', '.join(KLAENGE)} "
                         "(kombinierbar mit +, z. B. regen+klangschalen)")
    minuten = float(auftrag.get("minuten") or 10)
    fmt = str(auftrag.get("format") or "quer").lower()
    if fmt not in FORMATE:
        raise ValueError(f"Unbekanntes Format '{fmt}'. Möglich: quer, hoch")
    titel = auftrag.get("titel") or None
    bild = auftrag.get("bild") or None
    loop = auftrag.get("loop") or None
    if bild and loop:
        raise ValueError("Bitte entweder --bild oder --loop angeben, nicht beides.")
    vorschau = bool(auftrag.get("vorschau"))
    seed = auftrag.get("seed")
    seed = int(seed) if seed is not None else int.from_bytes(os.urandom(4), "big") % 100000
    bild = _aus_ordner(basis / bild, BILD_ENDUNGEN, seed) if bild else None
    loop = _aus_ordner(basis / loop, VIDEO_ENDUNGEN, seed) if loop else None
    if bild and not Path(bild).exists():
        raise ValueError(f"Bild nicht gefunden: {bild}")
    effekt = str(auftrag.get("effekt") or "auto").lower()
    if effekt not in ("auto", "keiner") and effekt not in EFFEKTE:
        raise ValueError(f"Unbekannter Effekt '{effekt}'. Möglich: auto, {', '.join(EFFEKTE)}, keiner")
    ausgabe = Path(auftrag.get("ausgabe") or "ausgabe")

    W, H = FORMATE[fmt]
    if vorschau:
        minuten = min(minuten, 0.5)
        W, H = W // 2, H // 2
    if minuten < 0.25:
        raise ValueError("Mindestens 0.25 Minuten (15 Sekunden).")
    T = int(round(minuten * 60 * FPS))
    dauer = T / FPS
    haupt = namen[0]

    name = f"{'+'.join(namen)}_{minuten:g}min_{fmt}_s{seed}" + ("_vorschau" if vorschau else "")
    ausgabe.mkdir(parents=True, exist_ok=True)
    ziel = ausgabe / f"{name}.mp4"
    print(f"\n▶ {name}")
    print(f"   Klang: {' + '.join(namen)} | Dauer: {_zeit(dauer)} | Format: {fmt} ({W}×{H}) | Seed: {seed}")
    start = time.time()

    with tempfile.TemporaryDirectory(prefix="ruhevideo_") as tmp:
        rng = np.random.default_rng([seed, 1])
        print("   [1/4] Hintergrund wird vorbereitet …")
        if loop:
            hg = VideoSzene(W, H, rng, loop, tmp, haupt)
        elif bild:
            sek = LOOP_SEKUNDEN["gewitter"] if haupt == "gewitter" else BILD_LOOP_SEKUNDEN
            hg = BildSzene(W, H, sek, rng, bild, haupt)
        elif haupt in ("regen", "gewitter"):
            hg = RegenSzene(W, H, LOOP_SEKUNDEN[haupt], rng, gewitter=(haupt == "gewitter"))
        elif haupt == "rauschen":
            hg = RauschSzene(W, H, LOOP_SEKUNDEN[haupt], rng)
        else:
            hg = KlangschalenSzene(W, H, LOOP_SEKUNDEN[haupt], rng)
        if "gewitter" in namen and hg.blitze is None:
            hg.blitze = Blitze(hg.L, rng)
        if effekt == "auto":   # eigene Fotos/Clips bekommen bei Regen automatisch die Fensterscheibe
            effekt = "fenster" if (bild or loop) and haupt in ("regen", "gewitter") else "keiner"
        if effekt in EFFEKTE:
            klasse, text = EFFEKTE[effekt]
            hg.effekt = klasse(W, H, hg.L, np.random.default_rng([seed, 2]),
                               staerke=1.3 if "gewitter" in namen else 1.0)
            hg.beschreibung += " " + text
        print(f"      Szene: {hg.beschreibung} (Loop {hg.L / FPS:.1f} s)")
        blitz_zeiten = hg.blitze.zeiten(dauer) if hg.blitze else None

        try:
            print("   [2/4] Ton wird abgestimmt (Lautheit messen) …")
            pegel, gemessen = pegel_bestimmen(namen, seed, dauer, blitz_zeiten)
            klaenge = baue_klaenge(namen, seed, dauer, blitz_zeiten)
            ton = Path(tmp) / "ton.m4a"
            ton_rendern(klaenge, pegel, dauer, ton)

            print("   [3/4] Bild …")
            teile = video_rendern(hg, T, tmp, W, H, titel, vorschau)

            print("   [4/4] Video wird zusammengesetzt …")
            zusammensetzen(teile, ton, dauer, ziel, tmp)

            # Vorschaubild (Thumbnail) für YouTube/Instagram
            vb = hg.bild(min(T - 1, 5 * FPS) % hg.L).copy()
            if titel:
                vb = titel_auflegen(vb, titel_ebene(titel, W, H, 1.3), 1.0)
            vimg = Image.fromarray(vb)
            if W > H:
                vimg = vimg.resize((1280, 720), Image.LANCZOS)
            vimg.save(ausgabe / f"{name}.jpg", quality=90)
        finally:
            hg.schliessen()

    info = {
        "datei": ziel.name, "klang": "+".join(namen), "minuten": minuten, "format": fmt,
        "aufloesung": f"{W}x{H}", "titel": titel, "seed": seed, "bild": bild, "loop": loop,
        "vorschau": vorschau, "effekt": effekt, "szene": hg.beschreibung, "loop_sekunden": round(hg.L / FPS, 2),
        "ton": {n: k.beschreibung() for n, k in zip(namen, klaenge)},
        "lautheit_probe_lufs": gemessen, "ziel_lufs": ZIEL_LUFS,
        "erstellt": datetime.now().isoformat(timespec="seconds"),
    }
    with open(ausgabe / f"{name}.json", "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=2)
    mb = ziel.stat().st_size / 1e6
    print(f"   ✔ Fertig in {_zeit(time.time() - start)}: {ziel}  ({mb:.1f} MB)")
    return ziel


def auftraege_laden(pfad):
    with open(pfad, encoding="utf-8") as f:
        daten = json.load(f)
    if isinstance(daten, dict):
        daten = daten.get("auftraege", [])
    if not isinstance(daten, list):
        raise ValueError("auftraege.json muss eine Liste von Aufträgen enthalten.")
    return daten


def main(argv=None):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    p = argparse.ArgumentParser(
        prog="ruhevideo.py",
        description="Ruhevideo – erzeugt Meditations- und Entspannungsvideos.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Beispiele:\n"
               "  python ruhevideo.py regen --minuten 10\n"
               "  python ruhevideo.py gewitter --minuten 60 --titel \"Gewitter zum Einschlafen\"\n"
               "  python ruhevideo.py klangschalen --format hoch --minuten 1\n"
               "  python ruhevideo.py regen+klangschalen --minuten 30\n"
               "  python ruhevideo.py auftraege.json")
    p.add_argument("klang", help="regen, gewitter, rauschen oder klangschalen "
                                 "(kombinierbar mit +) – oder eine Auftragsdatei (.json)")
    p.add_argument("--minuten", type=float, help="Länge in Minuten (Standard: 10)")
    p.add_argument("--format", choices=list(FORMATE), help="quer = 1920×1080 (YouTube), hoch = 1080×1920 (Instagram/Shorts)")
    p.add_argument("--titel", help="Text, der am Anfang sanft eingeblendet wird")
    p.add_argument("--bild", help="Eigenes Foto als Hintergrund – Datei oder Ordner (dann wählt der Seed ein Bild)")
    p.add_argument("--loop", help="Eigener Video-Clip als Hintergrund (wird wiederholt) – Datei oder Ordner")
    p.add_argument("--effekt", choices=["auto", *EFFEKTE, "keiner"],
                   help="Effekt über dem Bild: fenster = Regentropfen auf einer Scheibe, schnee, regen = Regenstriche. "
                        "auto (Standard): bei Regen/Gewitter mit eigenem Foto die Fensterscheibe")
    p.add_argument("--seed", type=int, help="Zufallszahl: gleicher Seed = gleiches Video, anderer Seed = andere Variante")
    p.add_argument("--vorschau", action="store_true", help="Schnelle Probe: 30 Sekunden, halbe Auflösung")
    p.add_argument("--ausgabe", help="Zielordner (Standard: ausgabe)")
    a = p.parse_args(argv)

    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        sys.exit("FFmpeg wurde nicht gefunden. Bitte installieren (https://ffmpeg.org) "
                 "und sicherstellen, dass 'ffmpeg' im Terminal aufrufbar ist.")

    vorgaben = {k: v for k, v in vars(a).items() if k != "klang" and v not in (None, False)}
    if a.klang.lower().endswith(".json"):
        pfad = Path(a.klang)
        auftraege = auftraege_laden(pfad)
        print(f"{len(auftraege)} Aufträge aus {pfad}")
        fehler = 0
        for nr, auftrag in enumerate(auftraege, 1):
            daten = dict(vorgaben)
            daten.update(auftrag)
            if a.vorschau:
                daten["vorschau"] = True
            try:
                video_erzeugen(daten, basis=pfad.parent)
            except Exception as e:
                fehler += 1
                print(f"\n   ✘ Auftrag {nr} fehlgeschlagen: {e}")
        print(f"\nFertig: {len(auftraege) - fehler} von {len(auftraege)} Videos erzeugt.")
        return 1 if fehler else 0
    try:
        video_erzeugen(dict(vorgaben, klang=a.klang))
    except (ValueError, RuntimeError) as e:
        sys.exit(f"\nFehler: {e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

# Ruhevideo

Erzeugt automatisch Meditations- und Entspannungsvideos für YouTube und Instagram.

- **Klänge:** Regen, Gewitter, weißes Rauschen, Klangschalen – auch kombiniert (`regen+klangschalen`)
- **Hintergrund:** selbst berechnete Szene, eigenes Foto (`--bild`) oder eigener Video-Clip (`--loop`)
- **Format:** quer 1920×1080 (YouTube) oder hoch 1080×1920 (Instagram Reels, YouTube Shorts)
- Alle Klänge und Szenen werden **selbst berechnet** – keine fremden Aufnahmen, keine Lizenzfragen.

## Installation

1. **Python 3.9 oder neuer** installieren (https://www.python.org).
2. **FFmpeg** installieren:
   - Windows: `winget install ffmpeg`
   - Mac: `brew install ffmpeg`
   - Linux: `sudo apt install ffmpeg`
3. Im Projektordner die Bibliotheken installieren:

   ```
   pip install -r requirements.txt
   ```

## Benutzung

```
python ruhevideo.py regen --minuten 10
python ruhevideo.py gewitter --minuten 60 --titel "Gewitter zum Einschlafen"
python ruhevideo.py klangschalen --format hoch --minuten 1
python ruhevideo.py rauschen --minuten 180
python ruhevideo.py regen --bild mein_foto.jpg
python ruhevideo.py rauschen --loop mein_clip.mp4
python ruhevideo.py regen+klangschalen --minuten 30
```

| Option        | Bedeutung                                                                   |
|---------------|-----------------------------------------------------------------------------|
| `--minuten`   | Länge in Minuten (Standard: 10, mindestens 0.25)                             |
| `--format`    | `quer` (Standard) oder `hoch`                                               |
| `--titel`     | Text, der am Anfang sanft ein- und wieder ausgeblendet wird                 |
| `--bild`      | Eigenes Foto als Hintergrund (mit sanftem Zoom, bei Regen mit Regentropfen) |
| `--loop`      | Eigener Video-Clip, wird nahtlos wiederholt (höchstens 60 s werden genutzt) |
| `--seed`      | Zufallszahl: gleicher Seed = gleiches Video, anderer Seed = andere Variante |
| `--vorschau`  | Schnelle Probe: 30 Sekunden in halber Auflösung                             |
| `--ausgabe`   | Zielordner (Standard: `ausgabe`)                                            |

### Mehrere Videos auf einmal

Aufträge in `auftraege.json` eintragen und starten:

```
python ruhevideo.py auftraege.json
python ruhevideo.py auftraege.json --vorschau     (alle Aufträge erst als kurze Probe)
```

Jeder Auftrag kennt dieselben Angaben wie die Optionen oben (`klang`, `minuten`, `format`,
`titel`, `bild`, `loop`, `seed`). Pfade zu Bildern und Clips gelten relativ zur JSON-Datei.
Schlägt ein Auftrag fehl, laufen die übrigen trotzdem weiter.

## Was herauskommt

Im Ordner `ausgabe` entstehen je Video drei Dateien:

- `regen_10min_quer_s4711.mp4` – das fertige Video (H.264 + AAC, für YouTube und Instagram geeignet)
- `regen_10min_quer_s4711.jpg` – ein Vorschaubild (Thumbnail) mit Titel
- `regen_10min_quer_s4711.json` – alle Einstellungen (Seed, Szene, Klangdetails), um das Video
  später genau so wieder zu erzeugen

## Abwechslung (wichtig für YouTube)

YouTube vergütet keine Massenware. Deshalb sieht und klingt jedes Video anders. Der **Seed**
bestimmt unter anderem:

- **Regen:** Stärke (leicht bis stark), Klangfarbe (dumpf bis hell), Tropfendichte, Pfützen-Tropfen,
  Szene (Stadt bei Nacht, Wald, Dämmerung, Blaue Stunde), Wind, Lichter
- **Gewitter:** wie Regen, dazu Blitze im Bild – der Donner folgt passend nach einigen Sekunden
- **Weißes Rauschen:** Klangfarbe, Farbwelt (Nachtblau, Polarlicht, Violett, Bernstein, Grau), Sterne
- **Klangschalen:** Anzahl und Tonhöhen der Schalen, Rhythmus, angeschlagen oder gerieben,
  Hall, leiser Grundton, Farbwelt und Atem-Rhythmus des Lichts

Ohne `--seed` wird jedes Mal ein neuer Seed gewählt und angezeigt.

## So funktioniert es (kurz)

- Der **Ton** wird in Stücken von ca. 3 Sekunden berechnet und direkt an FFmpeg weitergegeben –
  so brauchen auch Videos von mehreren Stunden kaum Arbeitsspeicher. Die Lautstärke wird
  automatisch auf ca. -18 LUFS angeglichen; ein vorausschauender Begrenzer fängt laute
  Donnerschläge sanft ab.
- Das **Bild** ist ein nahtloser Loop (20–45 Sekunden), der nur einmal berechnet wird. Danach
  setzt FFmpeg Einblendung, Loop-Kopien und Ausblendung ohne erneutes Umrechnen zusammen.
  Ein 3-Stunden-Video dauert deshalb nur wenige Minuten.

## Regeln dieses Projekts

- Es wird nichts automatisch veröffentlicht. Hochladen nur nach ausdrücklicher Freigabe.
- Keine Passwörter oder API-Schlüssel im Code.

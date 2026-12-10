# Ruhevideo

Erzeugt automatisch Meditations- und Entspannungsvideos für YouTube und Instagram.

- **Klänge:** Regen, Gewitter, weißes Rauschen, Klangschalen – auch kombiniert (`regen+klangschalen`)
- **Hintergrund:** selbst berechnete Szene, eigenes Foto (`--bild`) oder eigener Video-Clip (`--loop`)
- **Effekte über dem Foto:** Regentropfen auf einer Fensterscheibe, Schneefall oder Regenstriche
- **Format:** quer 1920×1080 (YouTube) oder hoch 1080×1920 (Instagram Reels, YouTube Shorts)
- Alle Klänge werden **selbst berechnet** – keine fremden Aufnahmen, keine Lizenzfragen.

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
python ruhevideo.py regen --bild bilder/wald                  (Blick durch eine verregnete Scheibe)
python ruhevideo.py klangschalen --bild bilder/winter --effekt schnee
python ruhevideo.py rauschen --loop mein_clip.mp4
python ruhevideo.py regen+klangschalen --minuten 30
```

| Option        | Bedeutung                                                                   |
|---------------|-----------------------------------------------------------------------------|
| `--minuten`   | Länge in Minuten (Standard: 10, mindestens 0.25)                             |
| `--format`    | `quer` (Standard) oder `hoch`                                               |
| `--titel`     | Text, der am Anfang sanft ein- und wieder ausgeblendet wird                 |
| `--bild`      | Foto als Hintergrund (sanfter Zoom). Datei **oder Ordner** – bei einem Ordner wählt der Seed ein Bild |
| `--loop`      | Eigener Video-Clip, wird nahtlos wiederholt (höchstens 60 s werden genutzt) – Datei oder Ordner |
| `--effekt`    | `fenster`, `schnee`, `regen` oder `keiner`. Standard `auto`: bei Regen/Gewitter mit Foto die Fensterscheibe |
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
`titel`, `bild`, `loop`, `effekt`, `seed`). Pfade zu Bildern und Clips gelten relativ zur JSON-Datei.
Schlägt ein Auftrag fehl, laufen die übrigen trotzdem weiter.

## Was herauskommt

Im Ordner `ausgabe` entstehen je Video drei Dateien:

- `regen_10min_quer_s4711.mp4` – das fertige Video (H.264 + AAC, für YouTube und Instagram geeignet)
- `regen_10min_quer_s4711.jpg` – ein Vorschaubild (Thumbnail) mit Titel
- `regen_10min_quer_s4711.json` – alle Einstellungen (Seed, Szene, Klangdetails), um das Video
  später genau so wieder zu erzeugen

## Hintergrundbilder

### Effekte

- **Fensterscheibe (`fenster`):** Das Foto erscheint unscharf wie hinter Glas. Darauf liegen
  Regentropfen, die wie kleine Linsen den Hintergrund scharf und auf dem Kopf zeigen. Kleine
  Perlen haften still, neue Tropfen treffen auf, größere laufen ruckartig nach unten und
  hinterlassen eine Spur. Ein ganz normales Waldfoto wird so zum Blick aus dem Fenster.
- **Schnee (`schnee`):** Flocken in drei Tiefen – winzige ferne, mittlere und große unscharfe
  nahe Flocken, die leicht seitlich schwingen.
- **Regen (`regen`):** fallende Regenstriche.

Alle Effekte wiederholen sich nahtlos und funktionieren auch mit eigenen Video-Clips.

### Woher die Bilder kommen

- **Freie Bilder:** Im Ordner `bilder/` liegen gemeinfreie Fotos (CC0) von Wikimedia Commons –
  Herkunft und Lizenz stehen in `bilder/QUELLEN.md`. CC0 heißt: frei nutzbar, auch kommerziell,
  ohne Namensnennung. Weitere freie Quellen: Pexels, Pixabay, Unsplash (eigene, ebenfalls
  großzügige Lizenzen – bitte jeweils kurz prüfen).
- **KI-Bilder:** Vorlagen zum Kopieren stehen in `bilder/KI-PROMPTS.md`.
  Wichtig: ohne Tropfen und ohne fallenden Schnee erzeugen – das Programm fügt beides bewegt hinzu.

Für viele abwechslungsreiche Videos einfach mehrere Bilder in einen Ordner legen
(z. B. `bilder/wald/`) und `--bild bilder/wald` angeben.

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

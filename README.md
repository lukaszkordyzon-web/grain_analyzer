# Grain Analyzer

Uziarnienie hałdy urobku ze zdjęć z drona (np. DJI Matrice 3D/4D) — **bez trenowania**, na gotowym
modelu **FastSAM** (szybka segmentacja). Streamlit: kontury, krzywa uziarnienia (cumulative passing),
D10/D50/D90, kalibracja Kuz-Ram (ka, kn), porównanie kilku zdjęć, eksport CSV.

## Jak się używa
1. **Wgraj** jedno lub kilka zdjęć (oryginały z metadanymi).
2. **Skala i obszar**: klikasz na zdjęciu człowieka (czubek głowy i stopy) albo ścianę o znanej wysokości
   (górna i dolna krawędź), albo używasz znacznika ArUco na ziemi (wykrywany sam); potem dwa rogi
   obszaru hałdy. Aplikacja prowadzi przez kolejne punkty, są przyciski „Cofnij punkt” i „Wyczyść punkty”.
3. **Jak drobne kamienie mierzyć**: jedno pole (najmniejszy kamień w cm); aplikacja sama dobiera
   rozdzielczość i pokazuje liczbę kafelków oraz orientacyjny czas.
4. **Analizuj** to zdjęcie albo **wszystkie gotowe** naraz. Dla ≥ 2 zdjęć powstaje tabela porównawcza.

Skala wynika z wysokości kamery nad terenem (z człowieka / ściany / znacznika), kąta kamery i ogniskowej
(metadane DJI w oryginalnym pliku, inaczej ręcznie); liczona jest dla każdego wiersza zdjęcia.
Segmentacja (wolny krok) jest zapamiętywana: zmiana źródła skali, wzrostu człowieka/ściany albo
statystyk przelicza się natychmiast, bez ponownej segmentacji.

## Uruchomienie
```bash
pip install -r requirements.txt     # Linux/Streamlit Cloud: biblioteki systemowe w packages.txt
streamlit run app.py
pytest            # (pip install -r requirements-dev.txt) testy bez modeli (syntetyczna scena + stuby)
```
Wagi FastSAM (`FastSAM-s.pt`) pobierają się z GitHuba przy pierwszej analizie do
`~/.cache/grain_analyzer/weights` (`GRAIN_WEIGHTS_DIR`).

## Uruchomienie na własnym komputerze (szybciej)
Najszybciej z kartą NVIDIA; bez GPU nadal lepiej niż darmowy hosting (więcej RAM-u, brak limitu kafelków).
```bash
git clone https://github.com/lukaszkordyzon-web/grain_analyzer.git && cd grain_analyzer
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
# 1) PyTorch ze strony https://pytorch.org (wybierz swoją wersję CUDA dla karty NVIDIA)
# 2) reszta:
pip install -r requirements-local.txt
export GRAIN_MAX_TILES=40                               # Windows PowerShell: $env:GRAIN_MAX_TILES=40
streamlit run app.py
```
Skrót: `run_local.bat` (Windows) lub `./run_local.sh` (Mac/Linux). `GRAIN_DEVICE=cpu|cuda|mps` wymusza
urządzenie (MPS = Apple GPU, eksperymentalnie, nieprzetestowane). Aplikacja pokazuje w panelu bocznym,
czy liczy na GPU czy na procesorze.

## Drobnica (kamienie mniejsze niż próg pomiaru)
Nie jest widoczna na zdjęciu, więc wynik ma 3 warstwy:
1. *Skład powierzchni według frakcji* — zmierzone udziały klas + jawny wiersz „niezmierzone”.
2. *Granice niepewności* — dolna (niezmierzone pominięte) i górna (całe niezmierzone = drobnica).
3. *Szacunek dla całej hałdy* — rozkład Rosina–Rammlera dopasowany do wiarygodnej części krzywej
   (kamienie większe niż **próg dopasowania**) i przedłużony w dół (oznaczone jako szacunek; podane R²).

Próg dopasowania wyznacza się automatycznie osobno dla każdego zdjęcia. Aby porównać odstrzały,
ustaw w „Zaawansowane” jeden próg (np. 25 cm) dla wszystkich zdjęć: X50 i n są wrażliwe na ten próg.

## Kalibracja modelu odpału (Kuz-Ram)
Wpisujesz dane odpału (D, B, S, H, W, Q, BCL, CCL, siła MW, przyjęte A) — osobno dla każdego zdjęcia.
Aplikacja liczy predykcję Kuz-Ram (X50, n, K) i porównuje ją z rozkładem zmierzonym ze zdjęcia:
**ka = A zmierzone / A przyjęte**, **kn = n zmierzone / n z modelu**. Wzory (Cunningham) są w
`src/grain_analyzer/blast.py` — zweryfikuj je z normą u siebie. Zdjęcie pokazuje powierzchnię hałdy, więc
X50 bywa zawyżone, a n jest wrażliwe; współczynniki z jednego odpału są orientacyjne.

## Układ
```
app.py                       UI (kroki: zdjęcia → skala i obszar → dokładność → analiza → wyniki)
src/grain_analyzer/
  camera.py / drone.py       metadane DJI, skala z człowieka/ściany/znacznika, kafelkowanie, pomiar
  segmentation.py            FastSAM (ultralytics) + selekcja masek
  stats.py                   krzywa uziarnienia, granice, Rosin–Rammler, frakcje
  blast.py                   Kuz-Ram, ka i kn
  pipeline.py                segment_drone / measure_drone: całość, model wstrzykiwany (łatwe testy)
  viz.py / export.py         kontury kolorowane wg rozmiaru, krzywe, CSV
  scale.py / measure.py / depth.py   znacznik ArUco, kształt ziarna, głębia (biblioteka; poza interfejsem)
tests/
```

## Ograniczenia (świadome)
- Skala zakłada, że hałda leży w płaszczyźnie terenu punktu odniesienia (wyższe partie wychodzą lekko
  zawyżone). Człowiek/znacznik < ~15 px daje mało dokładną kalibrację.
- Pomiar jest 2D (rzut ziarna) i dotyczy powierzchni hałdy, nie całej objętości; to nie jest wprost
  analiza sitowa. Wynik jest orientacyjny.
- Gęsto stykające się ziarna mogą być sklejone; sprawdź podgląd konturów.

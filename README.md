# Rozpoznawanie aktywności (WISDM v1.1) – 1D-CNN i LSTM

Dane: `WISDM_ar_v1.1_raw.txt` – akcelerometr telefonu (x, y, z), 20 Hz, 36 osób, 6 aktywności.

## Instalacja (jednorazowo)

`torch-directml` (GPU AMD na Windows) działa tylko z Pythonem 3.12 lub starszym.

```powershell
winget install Python.Python.3.12
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

## Uruchomienie

```powershell
.venv\Scripts\python train.py
```

Opcje:

- `--model cnn` / `--model lstm` – tylko jeden model (domyślnie oba)
- `--epochs 50` – liczba epok (domyślnie 30)
- `--cpu` – wymuś CPU
- `--gpu 1` – wybierz kartę DirectML po numerze (domyślnie pierwsza dedykowana, nie zintegrowana)

Na starcie skrypt wypisuje listę kart i tę, na której liczy (`DirectML AMD Radeon RX 6800 XT`).

CNN trenuje się na karcie. LSTM zawsze idzie na CPU, bo DirectML nie obsługuje jego treningu; to mały model, więc trwa to krótko.

## Rozpoznawanie aktywności z nowego nagrania

```powershell
.venv\Scripts\python predict.py przyklad.csv
```

`przyklad.csv` to po 30 s każdej aktywności osoby 13 (zbiór testowy, model jej nie widział).

Własne nagranie: plik CSV z nagłówkiem i kolumnami przyspieszenia.

```powershell
.venv\Scripts\python predict.py moje.csv --cols ax,ay,az --hz 50 --model lstm
```

- `--cols` – nazwy kolumn osi x, y, z w pliku (domyślnie `x,y,z`)
- `--hz` – częstotliwość nagrania; skrypt sam przeliczy na 20 Hz
- `--model` – `cnn` (domyślnie) albo `lstm`

Żeby wynik miał sens, nagranie musi wyglądać jak dane WISDM:

- przyspieszenie **z grawitacją** (w spoczynku jedna oś ≈ ±9,8), a nie „linear acceleration”,
- jednostki **m/s²**; jeśli aplikacja podaje w g, pomnóż przez 9,81,
- telefon w **przedniej kieszeni spodni**.

## Co robi skrypt

1. Wczytuje surowy plik i pomija uszkodzone rekordy (kilka rekordów w jednej linii, brakujące osie, rekordy z samymi zerami).
2. Tnie ciągłe nagrania jednej osoby i jednej aktywności na okna po 80 próbek (4 s) z krokiem 40.
3. Dzieli dane **po osobach** (25 trening / 5 walidacja / 6 test, stały seed), żeby uniknąć przecieku danych.
4. Normalizuje kanały statystykami ze zbioru treningowego.
5. Trenuje z wagami klas (dane są niezbalansowane) i zapamiętuje epokę z najlepszym macro-F1 na walidacji.
6. Na zbiorze testowym wypisuje precision, recall, F1 i macierz pomyłek.
7. Zapisuje `models/cnn.pt` i `models/lstm.pt` (wagi, statystyki normalizacji, lista klas).

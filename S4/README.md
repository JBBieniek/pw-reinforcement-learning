# Snapshot 4 Full w Atari Breakout

## Demo na Windows

Polecenia wykonaj z głównego katalogu repozytorium. Do pokazu wystarczy CPU.
Przy pierwszym uruchomieniu na nowym komputerze przygotuj środowisko Pythona 3.12.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Uruchom jedną grę w standardowym Breakoucie. Wagi są już w repozytorium.

```powershell
.\.venv\Scripts\python.exe .\S4\demo.py --mode 0 --difficulty 0
```

Agent sam rozpoczyna grę i serwuje po utracie życia. Q lub Esc kończy pokaz.
Domyślne ziarno to `1847319063`. Opcja `--seed` zmienia start, a `--no-window` uruchamia grę bez okna i podaje wynik w terminalu.

| Wybór | Wagi | Decyzje treningowe | Cechy |
|---|---|---:|---|
| `--snapshot 1` | `weights/s1.pt` | 9 750 000 | Cztery klatki i trzy warstwy splotowe |
| `--snapshot 2` | `weights/s2.pt` | 6 000 000 | Cztery warstwy splotowe i maski piłki oraz paletki |
| `--snapshot 3` | `weights/s3.pt` | 6 500 000 | Maski i 11 cech ruchu |
| `--snapshot 4` (domyślnie) | `weights/full.pt` | 1 727 000 | Maski, 19 cech liczbowych i mapa 6 × 18 widocznych cegieł |

Warianty 0, 4, 12 to Breakout, a 32, 36, 44 to Breakthru. W trybach 4 i 36 można sterować piłką, w 12 i 44 mur jest niewidoczny przez większość gry. Wszystkie obsługują `--difficulty 0` i `--difficulty 1`.

## Ocena i trening S4

Test 100 gier na CPU z wag Full, bez okna i bez premii treningowych.

```powershell
.\.venv\Scripts\python.exe S4\experiments\SnapshotDDQN\evaluate.py --model S4\weights\full.pt --output outputs\full-test.json --episodes 100 --device cpu
```

Przykładowe rozpoczęcie treningu Full od zera na GPU. Wymaga PyTorch z obsługą CUDA i nowego katalogu wyniku.

```powershell
.\.venv\Scripts\python.exe S4\experiments\SnapshotDDQN\train.py --output outputs\full-new --decisions 2000000 --reward combo --brick-map --extra-physics --value-scale --wall-pool --wall-pool-prob 0.20 --velocity-pool --velocity-pool-prob 0.20 --late-pool-prob 0.10 --second-pool-prob 0.10 --buffer-capacity 700000 --train-freq 2 --frame-skip 4 --gamma 0.995 --lr 0.00005 --seed 3538471239 --eval-every 500000 --eval-episodes 100 --device cuda
```

Każdy dołączony plik zawiera wagi sieci głównej, konfigurację i numer kroku. Dla S4 opcja `--start S4\weights\full.pt` rozpoczyna dalszą naukę z nowym optymalizatorem i pustym buforem. Liczba przekazana do `--decisions` określa dodatkowy budżet. Lokalny pełny zapis treningowy `model.pt` zachowuje również sieć docelową, stan optymalizatora i generatory losowe. Bufor doświadczeń i pule stanów gry zapełniają się ponownie.

# Подсчёт машин на АЗС

Итоговый ансамбль находится в `models/azs_v3`. В ней сохранены четыре исходные папки прогонов с их файлами `weights/best.pt` и корректор `refiner.npz`. Порядок установки Python, PyTorch и зависимостей приведён в [install_requirements.md](install_requirements.md).

Команды ниже рассчитаны на PowerShell. Запускай их из корня проекта.

```powershell
$py='./.venv/Scripts/python.exe'
$runs='runs/azs'
$device='0'                     # Для процессора указать cpu вместо 0
$out='results'

# Выбери один чекпоинт для блока старых версий
# $weights='yolo26s.pt'  # AZS V1
$weights="$runs/azs_v2_1280/weights/best.pt"  # AZS V2
```

## Синтаксис main.py

```text
main.py [-h] [--config ПУТЬ] [--out ПАПКА] [--weights ФАЙЛ] [--device УСТРОЙСТВО] КОМАНДА

live    [-h] [--camera ID] [--loop СЕКУНДЫ] [--count N] [--debug-html ФАЙЛ]
collect [-h] [--camera ID] [--loop СЕКУНДЫ] [--count N] [--debug-html ФАЙЛ]
image   [-h] ПУТЬ [--camera ID] [--labels ПАПКА] [--label-data ФАЙЛ]
grab    [-h] --camera ID
list    [-h] [--grep СТРОКА] [--map-url URL]
```

**Общие опции**

- `--config ПУТЬ` - файл настроек. По умолчанию - `cameras.yaml`.
- `--out ПАПКА` задаёт папку вывода. По умолчанию это `results`, для `collect` используется `datasets/azs_raw`.
- `--weights ФАЙЛ` запускает один чекпоинт в `live` или `image`. Например, `yolo26s.pt` для базовой модели. Размер входа одиночного детектора задаёт `imgsz` в конфиге.
- `--device УСТРОЙСТВО` выбирает устройство для детекции. `0` — первая видеокарта CUDA, `cpu` — процессор.
- `-h` или `--help` выводит справку по программе или по выбранной команде.

**Флаги команд**

- `--camera ID` выбирает камеру и её зону подсчёта (ROI). Флаг обязателен для `grab`. В `live` и `collect` без него обходятся все камеры, в `image` учитывается весь кадр.
- `--loop СЕКУНДЫ` задаёт интервал сбора кадров для `live` и `collect` опций. `--loop 0` без `--count` выполняет один обход. Без обоих флагов обход повторяется до Ctrl+C.
- `--count N` останавливает `live` или `collect` после сохранения N кадров. `--debug-html ФАЙЛ` сохраняет HTML карты для отладки.
- `ПУТЬ` для `image` — файл или папка с изображениями. `--labels ПАПКА` подключает YOLO-разметку для оценки. У каждого кадра должен быть одноимённый TXT. `--label-data ФАЙЛ` задаёт названия классов из `data.yaml` и используется вместе с `--labels`.
- `--grep СТРОКА` фильтрует результат `list` по названию камеры. `--map-url URL` позволяет указать адрес карты для поиска.

## Оценка модели

```text
python -m azs.evaluate [-h] [--config ПУТЬ] [--device УСТРОЙСТВО]
    [--accepted-test | --images ПАПКА --labels ПАПКА] [--label-data ФАЙЛ]
    [--baseline ВЕСА] [--finetuned ВЕСА] [--model ИМЯ=ВЕСА]...
    [--camera ID | --camera-rois] [--conf N]
    [--map-only | --summary-only] [--per-frame]
```

- `--accepted-test` выбирает принятый тест из 30 кадров без Заки Валиди и Октябрьской Революции. Без него и без явно заданных папок используется тест из 34 кадров без Заки Валиди.
- `--images` и `--labels` задают свою размеченную выборку. `--label-data` задаёт названия классов.
- `--baseline`, `--finetuned` и повторяемый `--model` оценивают выбранные чекпоинты. Без этих флагов запускается ансамбль.
- `--camera` выбирает один полигон, `--camera-rois` подбирает его по имени кадра. Полигоны применяются к подсчёту, а AP рассчитывается по всему кадру. `--conf` задаёт порог для счёта, Precision, Recall и F1.
- `--map-only` выводит AP, `--summary-only` — краткие итоги, `--per-frame` добавляет покадровую таблицу к полному выводу.


## Рабочие примеры

### AZS V3 (BEST) Финальная версия/Версия по умолчанию
```powershell
# Один обход всех настроенных камер с распознаванием. Для бесконечного цикла - задать число секунд после --loop.
& $py -X utf8 main.py --device "$device" --out "$out/live" live --loop 0

# Остановиться после 15 успешно обработанных кадров
& $py -X utf8 main.py --device "$device" --out "$out/live" live --count 15

# Распознать один текущий кадр с выбранной камеры
& $py -X utf8 main.py --device "$device" --out "$out/live" live --camera komarova --count 1

# Распознать сохранённый кадр и применить ROI этой камеры
& $py -X utf8 main.py --device "$device" --out "$out/image" image "$out/komsomolskaya_frame.jpg" --camera komsomolskaya
```


#### Доп.Инструментарий (Сбор кадров, разметка ROI)
```powershell
# Цикличный сбор кадров без распознавания. использовался для сбора датасета.
& $py -X utf8 main.py collect --loop 1800

# Найти камеру по названию на карте
& $py -X utf8 main.py list --grep 'Комсомольская'

# Сохранить исходный кадр с выбранной камеры
& $py -X utf8 main.py --out "$out" grab --camera komsomolskaya

# Открыть кадр для разметки зоны АЗС
& $py -X utf8 tools/roi_picker.py "$out/komsomolskaya_frame.jpg"
```

После разметки вставь строку `roi` в запись камеры в `cameras.yaml` и проверь полигон командой `image` из блока AZS V3.

### Старые версии - AZS V1 (yolo26s.pt) и AZS V2 (Обученная)
Выбери нужный файл в `$weights` в начале README. Для обеих моделей команды одинаковые. В репозитории есть базовая YOLO26s и итоговый ансамбль V3. AZS V2 используется из локальной папки `runs`.

```powershell
# Один обход всех настроенных камер
& $py -X utf8 main.py --weights "$weights" --device "$device" --out "$out/legacy/live" live --loop 0

# Остановиться после 15 успешно обработанных кадров
& $py -X utf8 main.py --weights "$weights" --device "$device" --out "$out/legacy/live" live --count 15

# Распознать один текущий кадр с выбранной камеры
& $py -X utf8 main.py --weights "$weights" --device "$device" --out "$out/legacy/live" live --camera komarova --count 1

# Распознать сохранённый кадр и применить ROI этой камеры
& $py -X utf8 main.py --weights "$weights" --device "$device" --out "$out/legacy/image" image "$out/komsomolskaya_frame.jpg" --camera komsomolskaya
```

## Статистика

Все три команды запускают итоговый ансамбль на одном и том же принятом тесте из 30 кадров. Контрольные значения — **70,25% mAP50–95** по всему тесту и **70,96%** в среднем по камерам.
Для прогона положи локальный размеченный датасет в `datasets/AZS_Dataset.v3_vehicle_no_zaki`. Состав папок указан в [инструкции установки](install_requirements.md).

```powershell
# Стандартная сводка в формате «Итоги evaluate»
& $py -X utf8 -m azs.evaluate --accepted-test --device "$device" --camera-rois --summary-only

# Только AP50, AP75 и оба значения mAP50–95
& $py -X utf8 -m azs.evaluate --accepted-test --device "$device" --map-only

# Полная статистика с разбивкой по сценариям и таблицей по кадрам
& $py -X utf8 -m azs.evaluate --accepted-test --device "$device" --camera-rois --per-frame
```

В `live` и `image` изображения с рамками и `results.csv` сохраняются в папку вывода.

В редакторе ROI левая кнопка добавляет точку, правая или Backspace удаляет последнюю. Enter выводит строку `roi` в консоль.

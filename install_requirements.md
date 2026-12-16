# Установка проекта AZS Counter

Рекомендуемая версия — **Python 3.11 x64**. После клонирования открыть корень проекта в VS Code и выполнить команды в PowerShell. Локальное окружение `.venv` создаётся на каждом компьютере.

## 1 Создать виртуальное окружение

```powershell
py -3.11 -m venv .venv
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install --upgrade pip
```

Если установлена только одна версия Python и команда `py` недоступна, проверь `python --version` и используй `python -m venv .venv`. В VS Code выбери `Python: Select Interpreter` и укажи `.venv\Scripts\python.exe`. Команды с `& $py` работают без активации окружения.

## 2 Установить PyTorch и остальные зависимости

Выбери один вариант PyTorch. Для NVIDIA используется сборка CUDA 12.8, с которой проверяли проект на RTX 3060 Ti. Нужен совместимый драйвер NVIDIA. [Версии PyTorch и варианты установки](https://pytorch.org/get-started/previous-versions/)

```powershell
# NVIDIA с CUDA 12.8
& $py -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
```

```powershell
# Только CPU
& $py -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cpu
```

Затем установить зависимости проекта:

```powershell
& $py -m pip install -r requirements.txt
& $py -m pip check
```

В `requirements.txt` перечислены версии Ultralytics, PyTorch, TorchVision, NumPy, OpenCV, Requests, PyYAML и Pillow. Сам файл задаёт версии, а выбор CUDA или CPU делается при установке PyTorch с нужного индекса. ROI Picker требует обычный `opencv-python` с GUI. Для камер используется видеобэкенд FFmpeg в OpenCV.

Если `pip check` в старом окружении сообщает о конфликте `torchaudio` и `torch`, создать чистую `.venv` по инструкции выше. Проект не использует `torchaudio`. Включать `--system-site-packages` при создании окружения не нужно.

## 3 Проверить запуск

```powershell
& $py -c "import torch, torchvision, cv2; print(torch.__version__, torchvision.__version__, cv2.__version__); print('CUDA:', torch.cuda.is_available())"
& $py -X utf8 tests/test_core.py
& $py -X utf8 main.py --device 0 live --camera komarova --count 1
```

Для CPU в последней команде указать `--device cpu`. Ансамбль подгружает четыре файла `weights/best.pt` из папок прогонов в `models/azs_v3` и корректор `refiner.npz`. Все пять файлов входят в одну конфигурацию V3.

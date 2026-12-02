# Семплінг і стиснення графів зі збереженням структурних властивостей

Код магістерської роботи: метод PPS (Property-Preserving Sampling).

## Швидкий старт
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
pip install -e .
python scripts/download_data.py
pytest -q
```

## Структура
| Папка | Призначення |
|---|---|
| `src/pps/data.py` | завантаження графів |
| `src/pps/metrics/` | властивості та відстані |
| `src/pps/samplers/` | базові методи та PPS |
| `src/pps/experiments/` | запуск експериментів E1–E8 |
| `configs/` | параметри експериментів |
| `scripts/` | допоміжні скрипти |
| `notebooks/` | дослідження та візуалізація |
| `results/` | таблиці й графіки |
| `tests/` | тести |

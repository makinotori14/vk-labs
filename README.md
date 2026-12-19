# CG Lab02

Вариант 6 — Пирамид

## Отчёт

[PDF](docs/report/report.pdf) · [LaTeX и инструкция сборки](docs/report/README.md)

## Запуск

```bash
cmake --preset debug
cmake --build build-debug --parallel
./build-debug/vulkan-starter-app
```

Шейдеры компилируются в каталог сборки. Путь к ним задаётся при сборке,
поэтому запускать приложение можно из любой рабочей папки.

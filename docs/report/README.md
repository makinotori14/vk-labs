# Отчёт по лабораторной работе №4

**Хан Альберт Олегович, М8О-307БВ-24.** Вариант 6 — пирамида.

- [Готовый PDF](report.pdf).
- [Исходный LaTeX](report.tex); оформление и титульный лист — `preamble.tex`.
- `images/01.png`–`03.png` — три снимка работающего приложения.

Структура повторяет предоставленный `docs/report_example.docx`:
титульный лист, условие, метод решения, результаты, выводы.
Описание соответствует реализации ветки `lab04` (исходный коммит `25b7980`).

## Сборка PDF

Из корня репозитория:

```bash
cd docs/report
latexmk -xelatex -interaction=nonstopmode -halt-on-error report.tex
```

Без latexmk выполните `xelatex -interaction=nonstopmode -halt-on-error report.tex`
дважды, чтобы обновить ссылки на рисунки. Нужен XeLaTeX с пакетами
`extsizes`, `fontspec`, `babel` с русским языком и переносами, `geometry`,
`amsmath`, `amssymb`, `graphicx`, `float`, `caption`, `setspace`, `indentfirst`,
`enumitem`, `hyperref`, `microtype`. Шрифты — Times New Roman, Arial,
Courier New; при их отсутствии выбираются CMU Serif, CMU Sans Serif,
CMU Typewriter Text из пакета `cm-unicode`. В Overleaf выберите XeLaTeX.

## Скриншоты и воспроизведение

PNG размером 2560×1440 получены на macOS через MoltenVK: сохранён
цветовой буфер настоящего Vulkan-приложения после отрисовки сцены и ImGui,
до презентации. Системный захват экрана был недоступен, поэтому использовалась
временная копия исходников с чтением кадра через transfer-буфер и установкой
значений существующих контролов. Геометрия, шейдеры и алгоритм рендеринга
не изменялись. В итоговую ветку служебные изменения не включены.
Кадры конвертированы из PPM в PNG без ретуши и изменения размера.

Для повторения сцен соберите приложение по инструкции в корневом README.
Перед **каждым** сценарием нажимайте **Reset**, затем задавайте:

| Кадр | Параметры поверх Reset |
|---|---|
| `01.png` | Без изменений: свет Pitch = −45°, Yaw = 45°, Shadow area = 12, Depth bias = 1.25, Slope bias = 1.75. |
| `02.png` | Directional light: Light pitch = −25°, Light yaw = 80°. |
| `03.png` | Model: Position Y = 0.8, Rotation = 35°; Shadow mapping: Shadow area = 8. Свет и bias исходные. |

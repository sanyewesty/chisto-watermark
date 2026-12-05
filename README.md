# Чисто

Пакетное удаление видимых водяных знаков в браузере. Вход: JPG, PNG или WebP. Выход: PNG исходного размера или ZIP. Пользовательские файлы и маски обрабатываются в воркере и остаются на устройстве. Статический сайт размещается в том числе в подпапке GitHub Pages.

Белая подпись TikTok проверяется отдельно по значку и `@имени`. Если подпись подтверждена, обрабатывается только её область. Другие знаки в таком кадре могут остаться. Слишком широкая или плотная общая маска блокирует восстановление и экспорт. Кисть и ластик позволяют уточнить маску отдельного файла.

## Запуск

Node.js 24 и pnpm 11.

```sh
pnpm install --frozen-lockfile
pnpm models:download
pnpm dev
pnpm build
pnpm exec playwright install chromium webkit
pnpm test
```

Сборка создаёт `dist/`. Команда `pnpm models:download` загружает закреплённый ONNX LaMa и сверяет SHA-256. В приложении браузер скачивает статические веса с адреса сайта и проверяет копии в IndexedDB. WebGPU используется при наличии адаптера, WASM при его отсутствии или ошибке. Для принудительной проверки CPU откройте сайт с `?wasm`. Workflow ветки собирает артефакт предпросмотра. GitHub Pages публикуется только из `main`.

## Модели и обучение

- **U-Net с MobileNetV3-Large**. Обучен на знаках, наложенных на фотографии и процедурные фоны. ONNX принимает RGB `float32[1,3,160,160]` с нормализацией ImageNet и выдаёт карту вероятностей `float32[1,1,160,160]`. Сопоставление полного кадра с локальными окнами помогает отфильтровать ложные срабатывания. Обучение и тестирование используют разные исходные фотографии.
- **LaMa INT8**. Веса [браузерного ONNX-экспорта](https://huggingface.co/g-ronimo/lama/tree/386a67cedf9b8bb4fe76798c10c8d77abc0a5cc8) занимают 62 074 990 байт. Модель получает RGB и маску одним тензором `float32[1,4,512,512]`. Сайт передаёт области с контекстом и возвращает предсказание только в отмеченные пиксели. Экспорт помечен Apache-2.0. Для исходных весов Big-LaMa есть [ответ соавтора](https://github.com/advimman/lama/issues/230#issuecomment-1817604197) со ссылкой на лицензию репозитория и [открытый вопрос](https://github.com/advimman/lama/issues/368) об отдельной лицензии весов.
- Лимит изображения — 16 Мп на мобильных и 32 Мп на компьютере, до 16384 px по стороне. Большие файлы получают ошибку с указанием предела. Изображения обрабатываются последовательно. ZIP читает готовые PNG по одному, а итоговый архив браузер собирает локально.

Для воспроизведения обучения используйте Python 3.12 и совместимую пару torch 2.8 / torchvision 0.23, Pillow, NumPy и ONNX. Загрузка ImageNet-весов энкодера происходит на этапе обучения. Генератор автоматически создаёт исходник, изображение со знаком и пиксельную маску.

```sh
python tools/train_detector.py --epochs 8 --samples 768 --photo-cache /path/to/photo-cache --out /path/to/detector.onnx
```

Инструменты обучения и тестовые изображения остаются в исходниках. Для проверки детектора используйте `python tools/benchmark_detector.py public/models/watermark-mnv3-v1.onnx --photo-cache /path/to/photo-cache --threshold .65 --agreement --trials 3`. Для сравнения восстановления с прежней моделью есть `python tools/benchmark_inpainting.py --migan /path/to/migan_pipeline_v2.onnx --lama public/models/lama_512_int8.onnx`.

Для проверки всей цепочки на фотографиях создайте пакет командой `python tools/export_photo_pairs.py --photo-cache /path/to/photo-cache --out /path/to/photo-fixtures`. Добавьте `--clean-only` и укажите отдельный выходной каталог для замера ложного экспорта чистых фото. Укажите нужный каталог в переменной `CHISTO_PHOTO_FIXTURES` и запустите `pnpm exec playwright test photos.spec.ts --project=desktop-chromium`. Тест сохраняет показатели до и после в прикреплённом JSON.

Для отдельного кандидата используйте `python tools/train_detector.py --photo-cache /path/to/photo-cache --from-onnx public/models/watermark-mnv3-v1.onnx --out /path/to/candidate.onnx --samples 768 --epochs 4 --hard-negatives 160 --clean-weight 2.5 --threads 8`. Переменная `CHISTO_DETECTOR_ONNX` подключает его только в тестовом браузере. Веса сборки остаются прежними.

Флаг `--cc0-backgrounds` расширяет обучающий набор фотографиями CC0. Для проверки на отдельных фото добавьте `--holdout validation` или `--holdout test` к команде генерации. Источники и лицензии указаны в `tools/photo-holdout.json`.

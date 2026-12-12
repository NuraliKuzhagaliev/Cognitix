# Детекторы без AGPL и сервинг 4–8 камер на одной NVIDIA GPU

Дата исследования: 2026-12-12. Источники: официальные репозитории, LICENSE-файлы, статьи arXiv, документация NVIDIA, Ultralytics и Roboflow. Ссылки на каждый факт собраны в разделе «Источники» под номерами [N].
Уверенность: **В** — высокая (первоисточник прочитан), **С** — средняя (первоисточник неполный или источники расходятся), **Н** — низкая (вторичный источник или косвенные данные).

---

## 1. Краткий ответ

- Замена YOLO11 без AGPL есть. Основные кандидаты — **RF-DETR N/S/M/L** (код и веса Apache-2.0) и **D-FINE N/S/M** (код Apache-2.0; веса, обученные только на COCO). На RF100-VL (100 небольших датасетов) оба в статье RF-DETR обходят YOLO11 на 2–5 AP при близкой задержке на T4 [2]. Все цифры этой статьи — замеры Roboflow, то есть автора одного из кандидатов.
- **Ловушки с лицензиями.** DEIMv2 и EdgeCrafter (ECDet) только для некоммерческого использования [8][11]. RF-DETR Atto/Femto/Pico/XL/2XL идут под Roboflow PML 1.0: для коммерческого self-hosting нужен Enterprise add-on [1][3]. Ultralytics-порт RT-DETR лежит внутри AGPL-пакета [15]. Чекпойнты, предобученные на Objects365, авторы D-FINE прямо называют «не очищенными» для коммерции [5]. RF-DETR тоже предобучен на Objects365 [2] — это вопрос к юристу.
- **Сервинг.** Для одного разработчика подходит один Python-процесс: декод NVDEC (FFmpeg/PyAV или GStreamer) по потоку на камеру → «последний кадр» с каждой камеры → батч 4–8 → ONNX Runtime с TensorRT EP в FP16 и кэшем движков → трекер и правила на CPU. Аппаратный декодер справится с запасом: Ada даёт 903 кадр/с 1080p H.264 на один NVDEC [20], а нам нужно 100–200 кадр/с. DeepStream — только Linux, свой EULA и запрет публиковать бенчмарки [18][19]. Triton для одной машины избыточен.

---

## 2. Сводная таблица детекторов

Задержки взяты из официальных источников, условия у всех разные. Напрямую их сравнивать нельзя (см. примечания).

| Модель | Лицензия кода | Лицензия весов / данные предобучения | COCO AP50:95 | AP_S (COCO) | Задержка и условия | Параметры | Дообучение на своих данных | ONNX / TensorRT | Уверенность |
|---|---|---|---|---|---|---|---|---|---|
| **RF-DETR-N** | Apache-2.0 [1] | Apache-2.0 [1]. Предобучение на Objects365, бэкбон DINOv2 (Apache-2.0) [2][13] | 48.4 (README, 384 px) [1]; 48.0 (аннотация статьи) [2] | 25.2 [2] | 2.3 мс, T4, TensorRT FP16, batch 1 [1] | 30.5 M [1] | `pip install rfdetr`, форматы COCO и YOLO, ранняя остановка, `batch_size="auto"` [4]. RF100-VL AP 57.7 [1] | ONNX (opset 17, `model.export()`), TensorRT через trtexec или `format="tensorrt"`; движок привязан к семейству GPU [6] | В |
| **RF-DETR-S** | Apache-2.0 | Apache-2.0, то же предобучение | 53.0 (512 px) [1] | 32.0 [2] | 3.5 мс, те же условия [1] | 32.1 M | то же; RF100-VL 60.2 [1] | то же | В |
| **RF-DETR-M** | Apache-2.0 | Apache-2.0 | 54.7 (576 px) [1] | 36.1 [2] | 4.4 мс [1] | 33.7 M | RF100-VL 61.2 [1] | то же | В |
| **RF-DETR-L** | Apache-2.0 | Apache-2.0 | 56.5 (704 px) [1] | нет данных | 6.8 мс [1] | 33.9 M | RF100-VL 62.2 [1] | то же | В |
| RF-DETR A/F/P, XL, 2XL, NAS | Apache-2.0 (пакет) | **PML 1.0**: коммерция только на платформе Roboflow, self-hosting требует Enterprise add-on [1][3] | 30.5–60.1 [1] | — | 1.0–17.2 мс [1] | 7.4–126.9 M | — | — | В |
| RF-DETR-Seg N…2XL | Apache-2.0 | Apache-2.0 (все размеры) [1] | mask AP 40.3–49.9 [1] | — | 3.4–21.8 мс [1] | 33.6–38.6 M | — | — | В |
| **D-FINE-N** | Apache-2.0 [5] | Отдельная лицензия весов не указана; веса COCO лежат в релизах GitHub. На obj365-чекпойнты есть предупреждение авторов [5] | 42.8 [5] | 22.9 [2] | 2.12 мс, T4, FP16, batch 1, TensorRT 10.4.0 [5] | 4 M [5] | Конфиг `custom_detection.yml`, только формат COCO, есть `obj2custom` [5] | `export_onnx.py` + `trtexec --fp16` [5] | В |
| **D-FINE-S** | Apache-2.0 | см. выше; S с Objects365 даёт 50.7, но это obj365-вес [5] | 48.5 [5] | 32.6 [2] | 3.49 мс [5] | 10 M | RF100-VL AP 60.3 (замер Roboflow) [2] | то же | В |
| D-FINE-M | Apache-2.0 | — | 52.3 [5] | 37.6 [2] | 5.62 мс [5] | 19 M | RF100-VL 60.6 [2] | то же | В |
| DEIM (на базе D-FINE / RT-DETRv2) | Apache-2.0 [7] | как у D-FINE | D-FINE-N 43.0, S 49.0, M 52.7 [7] | нет | Как у D-FINE; GPU в README не указан [7] | 4/10/19 M | Тот же формат COCO-custom [7] | export_onnx + trtexec [7] | В |
| **DEIMv2** (Atto…X) | **Собственная некоммерческая лицензия** [8] | Та же, «No rights are granted for Commercial Use» [8] | 23.8–57.8 [9] | S: 31.4 против 30.4 у DEIM (статья) [10] | 1.10–13.75 мс, GPU не указан [9] | 0.5–50.3 M | — | export_onnx; рекомендуется TensorRT ≥10.6 [9] | В — **исключить** |
| **EdgeCrafter ECDet** S–X | **Некоммерческая** («not permitted») [11] | то же | 51.7–57.9 (только COCO) [12] | нет | 5.41–12.70 мс, T4, FP16, TRT 10.6 [12] | 10–49 M | — | — | В — **исключить** |
| **RT-DETRv2** (lyuwenyu) S/M/L/X | Apache-2.0 [14] | Отдельной лицензии весов нет | 48.1 / 51.9 / 53.4 / 54.3 [14] | нет | 217 / 145 / 108 / 74 FPS, T4 TensorRT FP16 [14] | 20 / 36 / 42 / 76 M | Есть «Train custom data», `remap_mscoco_category` [14] | ONNX Runtime, TensorRT, OpenVINO (по README) [14] | В |
| RT-DETR в `ultralytics` | **AGPL-3.0** (весь пакет) [15] | AGPL | — | — | — | — | — | — | С (отдельной оговорки про RT-DETR на странице модели нет [16]) |
| **RT-DETRv4** S/M/L/X (2025-11) | Apache-2.0 [17] | Лицензия весов не указана. Учитель при дистилляции — DINOv3 ViT-B/16, у него своя DINOv3 License [17][29] | 49.8 / 53.7 / 55.4 / 57.0 [17] | нет | 3.66 / 5.91 / 8.07 / 12.90 мс, T4 (точность в таблице не указана) [17] | в README нет | COCO-custom, как у D-FINE [17] | export_onnx + trtexec --fp16 [17] | С (лицензия весов-учеников неясна) |
| LW-DETR tiny…xlarge | Apache-2.0 [21] | Веса на HF без отдельной лицензии; все модели предобучены на Objects365 [21] | 42.6–58.3 [21] | tiny 22.7 (статья RF-DETR) [2] | 2.0–19.1 мс, железо не указано [21] | 12.1–118 M | Последняя активность 2025-02 [21] | ONNX + TRT-скрипт (TRT 8.6) [21] | В; фактически вытеснен RF-DETR, построенным на нём [2] |
| YOLOX Nano…X | Apache-2.0 [22] | — | Nano 25.8 (416), s 40.5, m 46.9 (640) [22] | нет | s 9.8 мс, V100 (FP16/batch для таблицы не указаны) [22] | 0.91–99.1 M | Есть `train_custom_data.md` [22] | ONNX, TensorRT C++/Python [22] | В; **последнее обновление 2023-02**, устарел |
| PP-YOLOE+ s/m/l/x | Apache-2.0 (репозиторий) [23] | Есть веса, предобученные на Objects365 [24] | 43.7 / 49.8 / 52.9 / 54.7 [24] | PP-YOLOE-SOD для мелких объектов упомянут [23] | s: 333 FPS, V100 TRT FP16, batch 1 (TRT 6.0) [24] | 7.9–98.4 M | Нужен PaddlePaddle | paddle2onnx; «ONNX model only supports batch_size=1 now» [24] | В; последние новости репозитория — 2024-10 |

### Базовая линия Ultralytics (AGPL-3.0 или Enterprise)

| Модель | COCO AP50:95 (640) | AP_S | T4 TensorRT10, мс | Параметры | Лицензия | Уверенность |
|---|---|---|---|---|---|---|
| YOLO11n / s / m | 39.5 / 47.0 / 51.5 [25] | 17.3 / 26.1 / 29.1 (замер в статье RF-DETR) [2] | 1.5 / 2.5 / 4.7 [25] | 2.6 / 9.4 / 20.1 M | AGPL-3.0 + Enterprise [25] | В |
| YOLO12n / s / m | 40.6 / 48.0 / 52.5 [26] | нет | 1.64 / 2.61 / 4.86 (FP16) [26] | 2.6 / 9.3 / 20.2 M | AGPL. Ultralytics сама называет её community-релизом с нестабильным обучением и советует YOLO11/YOLO26 [26] | В |
| YOLO26n / s / m | 40.9 / 48.6 / 53.1 (e2e без NMS: 40.1 / 47.8 / 52.5) [27] | нет. Заявлены STAL и ProgLoss для мелких объектов [27] | 1.7 / 2.5 / 4.7 [27] | 2.4 / 9.5 / 20.4 M | AGPL + Enterprise; модели, дообученные на своих данных, по умолчанию тоже AGPL [27] | В |
| YOLO27 | — | — | — | — | Только анонс: «anticipated launch in early 2027», весов нет [28] | В |

**Сравнимость цифр.**
- Входное разрешение у RF-DETR разное по размерам: N — 384 px, S — 512, M — 576, L — 704 [1]. У YOLO и D-FINE — 640. Для 4K-кадров с мелкими объектами это важно: RF-DETR-N «видит» кадр мельче, тайлинг обязателен.
- Протоколы замера задержки отличаются. В статье RF-DETR: T4, TensorRT 10.4, CUDA 12.4, пауза 200 мс между проходами, CUDA graphs [2]. У Ultralytics — «T4 TensorRT10» [25]. У D-FINE — TRT 10.4.0, batch 1, FP16 [5].
- AP_S для YOLO11, D-FINE и LW-DETR взяты из таблицы Roboflow [2]. Собственных AP_S в README этих проектов нет.
- Параметров у RF-DETR-N примерно в 12 раз больше, чем у YOLO11n (30.5 M против 2.6 M) [1][25]. ONNX в FP32 по оценке около 4 байт × параметры ≈ 120 МБ против ≈ 10 МБ. Это арифметика, не замер.

---

## 3. Находки по детекторам

### RF-DETR (Roboflow)
- Пакет `rfdetr` 1.13.2 вышел 2026-12-12, лицензия Apache, Python ≥3.10 [3]. Для Atto/Femto/Pico/XL/2XL и NAS нужен `rfdetr[plus]` под PML 1.0 [1][3]. **В**
- Формулировка README: Apache-код и веса N/S/M/L можно поставлять «in closed-source, commercial products, including self-hosted deployments, without paying a license fee» [1]. **В**
- PML 1.0: права действуют, пока аккаунт Roboflow в порядке. Запрещено обходить учёт использования и извлекать базовые веса. Self-hosting требует Enterprise add-on [31]. Для офлайн-пакета у клиента PML-размеры фактически исключены. **В**
- Статья: ICLR 2026, arXiv 2511.09554, v2 от 2026-02-03. Бэкбон DINOv2 (S для N–L), предобучение на Objects365 [2]. **В**
- RF100-VL, AP / задержка из таблицы 4 статьи [2]:

  | | N | S | M |
  |---|---|---|---|
  | YOLO11 | 55.5 / 3.0 мс | 56.4 / 3.3 мс | 57.0 / 5.1 мс |
  | LW-DETR | 57.1 / 1.9 мс | 57.4 / 2.6 мс | 59.8 / 4.3 мс |
  | D-FINE | 58.2 / 2.0 мс | 60.3 / 3.5 мс | 60.6 / 5.6 мс |
  | RF-DETR | 57.8 / 2.5 мс | 60.9 / 3.7 мс | 61.7 / 4.6 мс |

  Вывод: на малых доменных датасетах DETR-семейство (RF-DETR, D-FINE) стабильно сильнее YOLO11. D-FINE-N даже чуть опережает RF-DETR-N. **В** (по цифрам), **С** (по выводу: цифры от Roboflow, повторить на своих данных).
- Дообучение. По умолчанию `lr=1e-4`, `lr_encoder=1.5e-4`, 100 эпох. Ранняя остановка по умолчанию выключена; есть `skip_best_epochs`, чтобы она не срабатывала на эпохе 0. Есть `gradient_checkpointing` (−30–40 % памяти, обучение примерно на 20 % медленнее). Эффективный батч по умолчанию 4. Разрешение должно делиться на `patch_size*num_windows` (детекция — кратно 32) [4][32]. **В**
- В приложении статьи сказано, что модели на RF100-VL «require more than 100 epochs to converge» [2]. Значит, на сотнях кадров обучение будет дольше, чем у YOLO. **С**
- Совет «lr 5e-5 для датасетов <1000 изображений» нашёлся только в зеркале документации (mintlify), на текущей официальной странице его нет [32][33]. **Н**
- Экспорт: ONNX opset 17. Фиксированный batch задаётся параметром `batch_size` (по умолчанию 1). TensorRT через trtexec. Движок строить на той же машине и семействе GPU, где будет инференс [6]. По поисковой выдаче, в более новых версиях есть `format="tensorrt"` [34] — сам не открыл, страница latest отдаёт редирект и 404. **С**

### D-FINE / DEIM
- D-FINE: код Apache-2.0. Последняя датированная новость в README — 2024-11-07 (D-FINE-N), то есть данные старше года [5]. **В**
- В README D-FINE есть важная оговорка: obj365-чекпойнты «may be subject to the Objects365 dataset terms» и «should not be assumed to be commercially cleared under the D-FINE license» [5]. Для коммерции брать только веса, обученные на COCO (N/S/M/L/X). **В**
- DEIM (CVPR 2025) — метод обучения поверх D-FINE и RT-DETRv2: +0.2–1.3 AP при той же архитектуре и задержке, Apache-2.0 [7]. Его дёшево проверить вторым прогоном в той же кодовой базе. **В**
- Свидетельств именно о малых датасетах помимо RF100-VL [2] не собрал. Независимых отчётов о сотнях изображений для D-FINE не нашёл. **Пробел.**

### DEIMv2, EdgeCrafter, H2-DETR (Intellindust)
- DEIMv2 распространяется под «DEIMv2 License»: «No rights are granted for Commercial Use»; веса под той же лицензией [8]. В README коммерческие запросы адресованы на почту компании [9]. **В**
- Сама статья DEIMv2 признаёт, что прирост от DINOv3 приходится в основном на средние и крупные объекты, а AP_S почти не меняется [10]. **С** (цифру взял из выдачи поиска по PDF)
- EdgeCrafter: «Commercial Use of the EdgeCrafter Materials is not permitted under this License» [11]. **В**
- H2-DETR открыли 2026-12-10 (запись в новостях README DEIMv2 и EdgeCrafter), заявлено улучшение на мелких объектах [9][12]. Лицензию не проверял. Другие модели этой лаборатории некоммерческие, поэтому без проверки LICENSE не рассматривать. **Н**

### RT-DETR / RT-DETRv2 / RT-DETRv4
- lyuwenyu/RT-DETR: Apache-2.0. v2 вышла 2024-07, v4 — 2025-11-18 [14]. **В**
- RT-DETRv4 (отдельный репозиторий RT-DETRs, ECCV 2026): код Apache-2.0. Веса на Google Drive, лицензия на них не указана. При обучении используется учитель DINOv3 [17]. DINOv3 License разрешает использование и распространение с условиями: запрет военного применения, производные распространяются только на условиях этого соглашения. Про дистилляцию в тексте ничего нет [29]. Распространяется ли DINOv3 License на ученика — вопрос к юристу. **С**
- RT-DETR внутри `ultralytics` подпадает под AGPL-3.0 всего репозитория [15]. На странице модели отдельной лицензионной оговорки нет [16]. **С**

### YOLOX, PP-YOLOE+, LW-DETR
- Все три под Apache-2.0 [21][22][23]. Но YOLOX не обновлялся с 2023-02 и заметно слабее по AP [22]. PP-YOLOE+ требует PaddlePaddle и экспортирует ONNX только с batch 1 [24]. LW-DETR — предшественник RF-DETR, предобучен на Objects365 [21]. В шорт-лист не включаю. **В**

### Новые разрешительные библиотеки
- LibreYOLO 1.8.0 (2026-11-15) — библиотека под MIT с YOLOv9, RF-DETR, YOLOX, D-FINE, DEIM, RT-DETR и другими. На PyPI сказано, что веса лицензируются отдельно: «Check the license of the specific Hugging Face repo» [30]. Можно рассмотреть как единый тренер для нескольких моделей, но зрелость не проверял. **Н**

---

## 4. Сервинг 4–8 RTSP-камер 1080p на одной NVIDIA GPU

### Требования в цифрах
8 камер × 25 кадр/с = до 200 кадров/с на декод и детектор. При 5 кадр/с — 40 кадров/с. Если на 4K-камерах тайлинг, число проходов детектора растёт кратно числу тайлов. Это арифметика.

### Аппаратный декод (NVDEC)
- Производительность одного NVDEC на 1080p H.264 / HEVC: Ada — 903 / 1641 кадр/с, Ampere — 748 / 1415, Turing — 771 / 1316 [20]. Замер при максимальной видеочастоте (Ada — 2160 МГц), Windows 11, Video Codec SDK 13.0. Результат масштабируется с частотой видеоблока, на ноутбучных GPU она может быть ниже [20]. **В**
- «All GeForce products consist of a single NVDEC». Явного лимита на число сессий декода нет: ограничивают производительность и память [20]. **В**
- 200 кадр/с 1080p H.264 — это около 22 % от паспортных 903 кадр/с Ada. Запас большой (расчёт).

### Таблица вариантов

| Вариант | Лицензия / распространение | ОС | Плюсы | Минусы | Уверенность |
|---|---|---|---|---|---|
| **ONNX Runtime + TensorRT EP** (fallback — CUDA EP), батч по камерам | ORT — MIT (не проверял в этой сессии). TensorRT runtime `.so/.dll` можно распространять внутри приложения с «material additional functionality», только для систем с NVIDIA GPU [35] | Windows и Linux | Тот же ONNX, что уже экспортирует платформа. Кэш движков (`trt_engine_cache_enable`), FP16/INT8, профили формы для батча (`trt_profile_min/opt/max_shapes`) [36] | Первый запуск строит движок долго. Кэш сбрасывается при смене модели, ORT или TRT [36]. В таблице совместимости doc указаны TRT 10.9 и CUDA 12.x [36]. Последняя версия ORT — 1.32.0 (13 ноября); в ней удалён in-tree TensorRT-RTX EP, вместо него plugin EP [37] | В |
| **Чистый TensorRT** (Python API) | Те же условия TensorRT SLA [35] | Windows и Linux | Минимум накладных расходов, полный контроль над батчем и потоками CUDA | Больше кода (буферы, профили, контексты). Движок привязан к GPU [6] | В |
| **NVIDIA DeepStream 9.2** | Открытая часть — Apache-2.0 (код) и CC-BY-4.0 (документация). Проприетарный runtime — под NVIDIA SDK SLA [18]. Распространяемы только runtime-файлы `.so` в составе приложения. **Запрещено публиковать результаты бенчмарков без письменного разрешения NVIDIA.** Только системы с NVIDIA GPU [19] | Только Linux: x86 Ubuntu 24.04, CUDA 13.2, TRT 10.16, драйвер 595+; Jetson. Нативного Windows нет [18] | Готовый конвейер: декод, батч, трекер, OSD. Референс на T4 — 31 поток 1080p30 H.264 (трафик-модель ResNet18 INT8 + трекер + 2 классификатора) [38] | Lock-in на GStreamer и NVIDIA. Ссылка на EULA ведёт на PDF версии DeepStream 6.0 (v. 2021-09-14) [19]; модератор форума в 2026-11 подтвердил, что он действует и для 9.2, но не ответил на вопрос о распространении библиотек [39] | В (условия), С (применимость старого EULA к 9.2) |
| **Triton Inference Server** 2.75.0 (NGC 26.11) | BSD-3-Clause [40] | Поддержку Windows в README не нашёл [40] | Динамический батчинг, ансамбли [40] | Отдельный сервер и gRPC/HTTP — для одной машины и 8 камер лишняя сложность | В (лицензия), Н (Windows) |
| Декод: **FFmpeg** (`-hwaccel cuda -hwaccel_output_format cuda`, `h264_cuvid`) | В configure FFmpeg `cuvid` и `nvdec` в списке autodetect, а nonfree только `cuda_nvcc` и `cuda_sdk` [41]. Значит, LGPL-сборка с NVDEC возможна. Сборка с `--enable-nonfree` «unredistributable» [41]. Для LGPL: динамическая линковка, исходники, указание в about/EULA [42] | Windows и Linux [43] | В гайде NVIDIA — несколько декодов в одном процессе с общим CUDA-контекстом [43] | Патентные вопросы по H.264/HEVC: NVIDIA прав на кодеки не даёт [19] | В |
| Декод: **PyAV** | LGPL (через FFmpeg) | — | Удобный Python API; в исходниках есть класс `HWAccel` [44] | По выдаче, поддержки CUDA в стандартных колёсах нет, нужна пересборка [44] | Н |
| Декод: **PyNvVideoCodec** 2.x | Расхождение: PyPI и страница разработчика говорят MIT, страница License в документации NVIDIA — SDK-лицензия [45] | — | Прямо NVDEC, кадры в памяти GPU | Поддержку RTSP не подтвердил | Н |
| Декод: **GStreamer nvcodec** (`nvh264dec`, `nvh265dec`) | gst-plugins-bad (LGPL — не проверял) [46] | не указано на странице [46] | Зрелый RTSP (`rtspsrc`), переподключения | Сложнее отлаживать из Python | С |
| Декод: **OpenCV** | — | — | — | Документацию по `CAP_PROP_HW_ACCELERATION` открыть не удалось (403) | **Пробел** |

### Опубликованные цифры пропускной способности
- DeepStream 7.1 (2024, старше года), конвейер ResNet18 TrafficCamNet INT8 + IOU-трекер + 2 SGIE, 1080p30, рендер выключен. Потоков H.264 / H.265: T4 — 31 / 45, A2 — 31 / 31, L4 — 68 / 81, A4000 — 24 / 49, A6000 — 49 / 101 [38]. Модель гораздо легче DETR, поэтому это верхняя граница, а не прогноз для нас. **В**
- NVDEC — таблица выше [20]. **В**
- Опубликованных первичных замеров «ORT + TensorRT EP, N камер» для GeForce и ноутбучных GPU не нашёл. **Пробел.** Мерить на своём железе.

### Реалистичная архитектура для одного разработчика
1. **Процесс-ридер на каждую камеру** (или поток): FFmpeg/PyAV с NVDEC, либо GStreamer `rtspsrc ! nvh264dec`. Ридер держит только **последний кадр**, старые отбрасывает. Переподключение с экспоненциальной паузой.
2. **Один инференс-цикл**: по тику собирает последние кадры всех камер (а для 4K — тайлы), делает letterbox на GPU и запускает **один батч** через ONNX Runtime + TensorRT EP (FP16, кэш движков, профиль батча 1…8 или 1…N_тайлов). Если движок TensorRT не собрался — fallback на CUDA EP.
3. **Пост-обработка по камерам на CPU**: трекер (уже есть в проекте), правила зон, линий, dwell и proximity, запись событий.
4. **Наблюдаемость**: задержка от кадра до события, fps на камеру, очередь, загрузка NVDEC и GPU (`nvidia-smi dmon`).
5. DeepStream стоит рассматривать только если клиенту нужно больше 16 камер и мы готовы к Linux-only поставке и EULA NVIDIA. Triton не нужен.

---

## 5. Ultralytics Enterprise License (только официальные страницы)
- Цены не публикуются: «tailored to each organization's size and specific use case», по запросу через форму. Лицензия может покрывать один проект или всю организацию [47]. **В**
- Условия (страница Enterprise Software License, на ней указана дата November 23, 2026) [48]. **В**
  - **Base License** (разработка, обучение, PoC) — «does not permit production deployment». Base Fee платится, даже если продакшн не активирован.
  - **Production License** активируется письменным уведомлением. Плата — Internal Use Fee или Commercial Distribution Fee. За неучтённое продакшн-использование — плата по прайсу плюс 1.5 % в месяц.
  - Ежегодный аудит (Annual Compliance Review). Автопродление на год, отказ от продления — за 45 дней. Цена при продлении может вырасти до 5 %.
  - Покрываются только модели, перечисленные в Order Form. «Future YOLO Models are not automatically included». Сублицензирования клиентам нет: лицензия «does not extend to any customers or end users».
  - После окончания срока уже проданные продукты остаются лицензированы. Непроданные и внутренние нужно остановить, дальше действует AGPL.
  - Поставка — downloadable on-prem, не SaaS.
- AGPL по странице лицензии: открыть нужно весь проект, включая скрипты, конфиги и, где применимо, веса. Это касается и моделей, обученных с нуля [47]. На странице YOLO26: экспортированная модель в закрытом продукте тоже требует Enterprise [27]. **В**

---

## 6. Рекомендация

**Детекторы для замера на нашем event-бенчмарке (те же данные: PPE, склад, 4K с тайлингом):**
1. **RF-DETR-N и RF-DETR-S** — основной кандидат на замену. Apache-2.0 на код и веса, официальный pip-пакет, активная разработка (релиз сегодня), лучший RF100-VL среди разрешительных моделей, сегментация тоже Apache. Риск: тяжелее YOLO по параметрам и обучению (больше 100 эпох на малых данных), вопрос предобучения на Objects365.
2. **D-FINE-N и D-FINE-S** (только COCO-веса), плюс прогон с обучением DEIM в той же кодовой базе. Сопоставимое качество на RF100-VL, D-FINE-N в 7.6 раза меньше по параметрам, чем RF-DETR-N (4 M против 30.5 M), лучший AP_S среди S/M. Риск: репозиторий почти не обновляется с конца 2024, на вход только COCO JSON.
3. **Базовая линия YOLO11n/s** (текущая) и **YOLO26n/s** как справочная AGPL-точка. Если Apache-модели проигрывают по полноте на мелких объектах больше допустимого, это аргумент за покупку Enterprise.

Что сравнивать: полнота и mAP по мелким объектам на тайлах, ложные события в сутки на event-бенчмарке, время дообучения на RTX 4060 Laptop 8 GB (сотни и тысячи кадров), задержка батча 4/8 через ORT-TRT FP16 на той же GPU, размер ONNX.

**Не брать:** DEIMv2, ECDet, H2-DETR (пока не проверена лицензия), RF-DETR A/F/P/XL/2XL, RT-DETR из `ultralytics`. Obj365-веса D-FINE — только после ответа юриста.

**Сервинг:** ORT + TensorRT EP, батч по камерам, NVDEC через LGPL-сборку FFmpeg или GStreamer, трекер и правила на CPU, всё в одном Python-приложении (архитектура в разделе 4). Переходить на чистый TensorRT, только если профайлинг покажет накладные расходы ORT.

---

## 7. Противоречия и пробелы
- **RF-DETR COCO N:** README даёт 48.4, аннотация статьи — 48.0. RF100-VL N: README 57.7, статья 57.8 [1][2]. Видимо, веса обновили после статьи. **С**
- **Список PML-моделей RF-DETR** в выдаче поиска по страницам roboflow.com/licensing расходился: только XL/2XL против A…2XL. README, PyPI и страница model-licenses сходятся на A/F/P/XL/2XL [1][3][31]. **В** по первоисточникам.
- **Лицензия PyNvVideoCodec:** MIT против NVIDIA SDK License [45].
- **EULA DeepStream:** ссылка ведёт на текст 2021 года (v6.0). Применимость к 9.2 подтверждена только модератором форума [19][39].
- **Нет первоисточника по лицензии Objects365:** на objects365.org/overview условий нет [49]. Вторичные агрегаторы пишут «research only / non-commercial» (не цитирую как факт).
- **Нет независимых замеров** D-FINE и RF-DETR на датасетах из сотен изображений: только RF100-VL от Roboflow.
- **Не проверено:** лицензия H2-DETR, поддержка Windows у Triton, аппаратный декод в колёсах OpenCV и PyAV, относительная скорость RTX 4060 Laptop и T4.

## 8. Вопросы, на которые ответит только юрист
1. Переходят ли ограничения датасета Objects365 (если он research-only) на веса RF-DETR N–L, предобученные на нём, и на наши модели, дообученные от этих весов? Roboflow заявляет коммерческую пригодность [1], авторы D-FINE для своих obj365-весов — нет [5].
2. Распространяется ли DINOv3 License на веса RT-DETRv4, обученные дистилляцией от DINOv3 [17][29]?
3. Условия COCO (аннотации и изображения Flickr с разными лицензиями) касаются всех COCO-предобученных весов, включая YOLO. Какой здесь у нас риск?
4. DeepStream EULA: достаточно ли нашего приложения для «material additional functionality»? Как быть с запретом публиковать бенчмарки (в том числе в маркетинге)? Как выполнять требование, чтобы условия нашего EULA были «consistent» с NVIDIA SLA [19]? Те же вопросы к TensorRT SLA [35].
5. Патентные лицензии на H.264/HEVC при поставке декодера: NVIDIA прямо отказывается их предоставлять [19].
6. Ultralytics Enterprise: считаются ли экспортированные ONNX-веса у клиента «Software» и нужна ли Commercial Distribution Fee на каждую поставку [48]?

## 9. Что проверить дальше
- Прочитать полный текст PML 1.0 и условия скачивания Objects365, если они есть.
- Прогнать RF-DETR-N/S и D-FINE-N/S на PPE-1000 и 4K-тайлах на RTX 4060 Laptop: время эпохи, пик VRAM, mAP и AP_S.
- Прототип «4–8 RTSP → NVDEC → ORT-TRT батч»: замерить fps и задержку на целевой GPU.
- Открыть LICENSE H2-DETR и посмотреть, есть ли у LibreYOLO собственные бенчмарки.

---

## Источники
1. RF-DETR README (лицензии, таблицы COCO и RF100-VL, T4 TRT FP16 bs1) — https://github.com/roboflow/rf-detr и https://raw.githubusercontent.com/roboflow/rf-detr/develop/README.md (прочитано 2026-12-12)
2. Robinson et al., «RF-DETR: Neural Architecture Search for Real-Time Detection Transformers», ICLR 2026, arXiv 2511.09554 v2 (2026-02-03) — https://arxiv.org/abs/2511.09554, https://arxiv.org/html/2511.09554v2
3. PyPI rfdetr 1.13.2 (2026-12-12) — https://pypi.org/project/rfdetr/
4. RF-DETR docs, Train — https://rfdetr.roboflow.com/latest/learn/train/
5. D-FINE README (Apache-2.0, T4 TRT 10.4.0, Objects365 license note) — https://github.com/Peterande/D-FINE, https://raw.githubusercontent.com/Peterande/D-FINE/master/README.md
6. RF-DETR docs, Export (v1.8.2) — https://rfdetr.roboflow.com/1.8.2/learn/export/
7. DEIM README — https://github.com/ShihuaHuang95/DEIM
8. DEIMv2 LICENSE.md — https://raw.githubusercontent.com/Intellindust-AI-Lab/DEIMv2/main/LICENSE.md
9. DEIMv2 README — https://github.com/Intellindust-AI-Lab/DEIMv2
10. DEIMv2 paper, arXiv 2509.20787 — https://arxiv.org/pdf/2509.20787
11. EdgeCrafter LICENSE.md — https://github.com/Intellindust-AI-Lab/EdgeCrafter/blob/main/LICENSE.md
12. EdgeCrafter README — https://github.com/Intellindust-AI-Lab/EdgeCrafter
13. DINOv2 README (Apache-2.0) — https://github.com/facebookresearch/dinov2
14. RT-DETR / RT-DETRv2 README — https://github.com/lyuwenyu/RT-DETR
15. Ultralytics repository (AGPL-3.0) — https://github.com/ultralytics/ultralytics
16. Ultralytics RT-DETR docs — https://docs.ultralytics.com/models/rtdetr/
17. RT-DETRv4 README — https://github.com/RT-DETRs/RT-DETRv4
18. NVIDIA DeepStream GitHub (9.2, лицензии, платформы) — https://github.com/NVIDIA/DeepStream
19. NVIDIA DeepStream SDK EULA + DeepStream Supplement (v. 2021-09-14), по ссылке с https://developer.nvidia.com/deepstream-eula — https://developer.download.nvidia.com/assets/Deepstream/DeepStream_6.0/NVIDIA_DeepStream_SDK_EULA_6.0.pdf
20. NVDEC Application Note, Video Codec SDK 13.0 — https://docs.nvidia.com/video-technologies/video-codec-sdk/13.0/nvdec-application-note/index.html
21. LW-DETR README — https://github.com/Atten4Vis/LW-DETR
22. YOLOX README — https://github.com/Megvii-BaseDetection/YOLOX
23. PaddleDetection README — https://github.com/PaddlePaddle/PaddleDetection
24. PP-YOLOE README (release/2.8) — https://github.com/PaddlePaddle/PaddleDetection/blob/release/2.8/configs/ppyoloe/README.md
25. Ultralytics YOLO11 docs — https://docs.ultralytics.com/models/yolo11/
26. Ultralytics YOLO12 docs — https://docs.ultralytics.com/models/yolo12/
27. Ultralytics YOLO26 docs — https://docs.ultralytics.com/models/yolo26/
28. Ultralytics Models overview (YOLO27 announced) — https://docs.ultralytics.com/models/
29. DINOv3 License — https://raw.githubusercontent.com/facebookresearch/dinov3/main/LICENSE.md
30. LibreYOLO on PyPI (1.8.0, 2026-11-15) — https://pypi.org/project/libreyolo/
31. Roboflow, RF-DETR Model Licensing — https://roboflow.com/model-licenses/rf-detr
32. RF-DETR docs, Training Parameters — https://rfdetr.roboflow.com/latest/learn/train/training-parameters/
33. Mintlify mirror of RF-DETR training parameters (вторичный) — https://www.mintlify.com/roboflow/rf-detr/train/training-parameters
34. RF-DETR docs, export (latest; редирект) — https://rfdetr.roboflow.com/latest/learn/export/
35. TensorRT Software License Agreement (обновлено 2026-11-18; supplement 2021-02-25) — https://docs.nvidia.com/deeplearning/tensorrt/latest/reference/sla.html
36. ONNX Runtime TensorRT EP docs — https://onnxruntime.ai/docs/execution-providers/TensorRT-ExecutionProvider.html
37. ONNX Runtime releases (v1.32.0) — https://github.com/microsoft/onnxruntime/releases
38. DeepStream 7.1 Performance — https://archive.docs.nvidia.com/metropolis/deepstream/7.1/text/DS_Performance.html
39. NVIDIA forum «Deepstream 9.* licensing» (2026-11) — https://forums.developer.nvidia.com/t/deepstream-9-licensing/388844
40. Triton Inference Server README — https://github.com/triton-inference-server/server
41. FFmpeg configure (HWACCEL lists, `--enable-nonfree`) — https://raw.githubusercontent.com/FFmpeg/FFmpeg/master/configure
42. FFmpeg License and Legal — https://ffmpeg.org/legal.html
43. NVIDIA, Using FFmpeg with NVIDIA GPU (SDK 13.0) — https://docs.nvidia.com/video-technologies/video-codec-sdk/13.0/ffmpeg-with-nvidia-gpu/index.html
44. PyAV hwaccel source (Debian) — https://sources.debian.org/src/python-av/16.0.1-1/av/codec/hwaccel.pyx; PyAV-CUDA — https://pypi.org/project/avcuda/0.2.3
45. PyNvVideoCodec license page — https://docs.nvidia.com/video-technologies/pynvvideocodec/license/index.html; PyPI — https://pypi.org/project/PyNvVideoCodec
46. GStreamer nvcodec — https://gstreamer.freedesktop.org/documentation/nvcodec/index.html
47. Ultralytics License — https://www.ultralytics.com/license
48. Ultralytics Enterprise Software License terms — https://www.ultralytics.com/legal/enterprise-software-license
49. Objects365 overview — https://www.objects365.org/overview.html
50. Roboflow100-VL, arXiv 2505.20612 (v4, 2025-10-22) — https://arxiv.org/abs/2505.20612

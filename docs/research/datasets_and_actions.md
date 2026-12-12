# Публичные данные для бенчмарка событий, детектора склада и распознавания действий

Исследование 2026-12-12. Только публичные страницы: ничего не скачано, аккаунтов не создано, условий не принято.
Уверенность: **В** — высокая (первоисточник прочитан), **С** — средняя (вторичный источник или первоисточник неполон),
**Н** — низкая (лицензия не найдена / источник недоступен). Числа без ссылки не приводятся; мои расчёты помечены «(расчёт)».

## Краткий ответ
1. **Реального видео склада с покадровыми рамками и id в открытом доступе нет** (подтверждено и в этом поиске). Ближе всего:
   NVIDIA PhysicalAI-SmartSpaces 2026 — синтетика, но в ней уже 901 человек, 121 погрузчик и 115 тележек, а в 2026 есть
   2 реальные тестовые сцены без разметки. Мы обучались на 6 людях — главный резерв в том, что набор используется не весь.
2. **Спокойные сцены для бенчмарка:** VIRAT Ground 2.0 (реальные неподвижные камеры, треки почти всех движущихся объектов,
   лицензия разрешает и коммерцию, но нужна подпись соглашения) + PersonPath22 (исчерпывающие треки, в т.ч. ночь, только
   некоммерческое) + MEVA (CC BY 4.0, 38 камер с тепловизорами, сотни часов, но треки только у участников действий — годится
   для «ложных в час» через ручной разбор тревог, не для пропусков).
3. **Действия:** поза (RTMPose/RTMO, Apache-2.0) → правила-автоматы по треку → проверка кандидата VLM (локальная
   Qwen2.5-VL/Qwen3-VL, Apache-2.0, или Claude). Свой скелетный классификатор — позже, на своих данных. Готовые
   видеоклассификаторы и скелетные веса упираются в лицензии (NTU — запрет коммерции, TimeSformer/VideoMAE v1 — CC BY-NC,
   Kinetics — видео YouTube) и в разрыв «постановка → жизнь» (F1 падений 93% → 52%).

---

## 1. Видео наблюдения с покадровыми рамками и id (реальные)

| Набор | Реал/синт | Что внутри | Размер | Разметка | Лицензия | Коммерция | Нам | Ув. |
|---|---|---|---|---|---|---|---|---|
| **VIRAT Ground 2.0** | реал | неподвижные HD-камеры (1080p/720p), парковки и входы, улица, день | 11 сцен, ~8.5 ч | рамки и треки людей/машин/предметов; 12 типов событий (вход/выход из здания, посадка в машину, переноска, бег…). Движущиеся объекты вне событий — «необязательны… (хотя в большинстве случаев есть)», стоящие машины — не всегда; треки (MTurk) иногда рвутся | VIRAT Video Dataset Usage Agreement: «lawful research and commercial purposes»; подписывает каждый пользователь; без передачи третьим лицам; Kitware может прекратить, тогда уничтожить копии **и производные** | **да** (по соглашению) | **eval (основной)**, train возможно | В |
| **MEVA** (KF1) | реал (актёры по сценарию + фон) | 38 камер RGB и тепловизионных ИК, помещения и улица, разное время суток | 328 ч наземного видео (на 12.2019); публичная разметка: 64 ч «evaluation-level» + 120.2 ч «training-level» | **только действия** (37 типов: вход через проём, оставленный пакет, кража, переноска тяжёлого, посадка в машину…); треки объектов — только на время участия в действии, рамки на первом, последнем и ключевом кадре | CC BY 4.0 (полный текст на сайте); права на приватность/образ лицензией не передаются | **да** | **eval «ложных в час»** с ручным разбором тревог; события «вход через проём» — как эталон для линии/зоны | В |
| **PersonPath22** (Amazon) | реал | 236 видео, «mostly static-mounted cameras», солнце/дождь/ночь; часть видео из MEVA | длительность не нашёл | «exhaustively annotated» amodal + visible рамки и id | CC BY-NC 4.0 (видео и разметка), код Apache-2.0; просьба не использовать для биометрии | нет | **eval** (внутренний: пропуски и ложные на людях) | В лицензия, С объём |
| **CHAD** (UNC Charlotte) | реал (постановка, IRB) | 4 неподвижные камеры, парковка; падения, драки, кражи, бег и др. | 412 видео, ~1.15 млн кадров (1.09 млн нормальных) ≈ 10.6 ч при 30 fps (расчёт) | id, рамки, ключевые точки на каждый кадр + покадровая метка аномалии | в репозитории значок Apache-2.0, но про данные: «For questions regarding licensing and commercial use… contact invent@charlotte.edu» | неясно | **eval** действий (падение/драка) и «ложных в час» на нормальных кадрах | С |
| MOT17 | реал | 7 последовательностей train, много с движущейся камеры | у нас найдено 72 с неподвижной камеры | рамки, id | CC BY-NC-SA 3.0 (+ условия третьих источников) | нет | почти бесполезен | В |
| MOT20 | реал | толпы: вокзал, площадь ночью, выход стадиона | 8 посл., train 8 931 кадр (5:57), test 4 479 (2:59) | рамки, id | CC BY-NC-SA 3.0 | нет | не спокойные сцены | В |
| DanceTrack | реал | танцы | 100 видео | рамки, id (MOT) | данные «non-commercial research purposes only», аннотации CC BY 4.0, код MIT | нет | не наша сцена | В |
| WILDTRACK (EPFL) | реал | 7 неподвижных камер, площадь | 400 размеченных кадров (2 fps) | рамки + позиции | **не указана** | неясно | не годится (мало кадров) | В |
| MMPTRACK (Microsoft) | реал (5 «simulated environments» в лабораториях: retail, lobby, industry, cafe, office) | многокамерный, помещения | ~5 ч train + ~1.5 ч val, 15 fps, 640×320 | рамки и id людей | «can only be used for research purpose»; подписанное соглашение по e-mail | нет | eval (помещения, есть «industry») | В |
| SOMPT22 | реал (видео из интернета) | наблюдение, люди | — | рамки, id | аннотации CC BY 4.0, набор «non-commercial research purposes only»; агрегаторы пишут CC BY-NC-SA 4.0 | нет | eval, низкий приоритет | С |
| PETS 2009 S2L1 | реал | 1 сцена, редкая толпа | — | GT на MOTChallenge | официальный сайт недоступен (DNS, 2026-12-12); зеркало: «source should be acknowledged» | неясно | нет | Н |
| Oxford Town Centre | реал (городская CCTV) | 1 камера | ~5 мин, 7 500 кадров | рамки | страница снята в 06.2020, снято без согласия | — | **не использовать** | С |
| CityFlow / AI City (реальные дороги) | реал | дорожные камеры | — | треки машин | форма запроса: «research purposes only; commercial use is strictly prohibited» | нет | не нужно (есть UA-DETRAC) | С |
| BDD100K | реал | видеорегистратор (не неподвижная камера) | — | — | противоречиво: Zenodo — BSD-3, офиц. страница недоступна | неясно | не подходит по типу камеры | Н |
| LLVIP (ночь, видимый+ИК) | реал | пары видимый/ИК при слабом свете, пешеходы | 30 976 изображений | рамки пешеходов | «non-commercial purposes» | нет | eval ночь/ИК детектора людей | В |
| **AI City 2024–2026, Track 1 (MTMC, склады)** | **синтетика** (Omniverse/IsaacSim; 2026 — плюс Cosmos Transfer 2.5) | склады, больницы, ритейл | см. раздел 2 | 2D/3D рамки, id | CC BY 4.0 | да | train / eval синтетики | В |

Вывод по разделу: для **пропусков** нужны полные треки — это VIRAT (коммерция разрешена) и PersonPath22/CHAD
(только внутренне). Для **ложных в час** полные треки не обязательны: на спокойной сцене тревог мало, каждую можно
разобрать вручную — для этого годятся длинные часы MEVA (CC BY 4.0, есть тепловизор и разное время суток).

## 2. Склад, промышленность, СИЗ

| Набор | Реал/синт | Классы | Размер | Лицензия | Коммерция | Нам | Ув. |
|---|---|---|---|---|---|---|---|
| **NVIDIA PhysicalAI-SmartSpaces MTMC_Tracking_2026** | синтетика + 2 реальные тест-сцены (Warehouse_026/027: только видео и калибровка, 60 с на камеру, GT «withheld») | Person 901, Forklift 121, PalletTruck 115, Transporter 71, роботы | 28 сцен, 353 камеры, 28.7 ч; train 000–019, val 020–022, test 023–027; ~50 ГБ без карт глубины | CC BY 4.0 | да (с атрибуцией) | **train (все train-сцены, а не 3)**, тест — по другому зданию | В |
| MTMC_Tracking_2025 | синтетика | Person 292, Forklift 13, роботы | 23 сцены, 504 камеры, 42 ч | CC BY 4.0 | да | train | В |
| MTMC_Tracking_2024 | синтетика | Person 2 481 | 90 сцен, 953 камеры, 212 ч, формат MOT | CC BY 4.0 | да | train (люди в помещениях) | В |
| **LOCO** (TUM) | реал (снято на ходу дешёвыми камерами в 5 логистических объектах) | forklift, pallet truck, pallet, small load carrier, stillage; **нет person** | 37 988 изображений, 5 593 размечено, 152 421 объект | CC0-1.0 | да | **train** техники и паллет | В (лиц.), С (реальность — одна поисковая выдача говорит о Flickr, README — о своей съёмке) |
| **Safe and Unsafe Behaviours** (Önal, Dandıl) | реал, CCTV завода (2 IP-камеры, Эскишехир) | 8 классов поведения на клип (4 безопасных, 4 опасных: нарушение прохода, перегруз погрузчика…) | 691 клип 1–20 с, 1080p, 24 fps; из ~4 000 ч записи | CC BY 4.0 | да | **отложенный реальный тест** (кадры доразметить: человек, погрузчик) | В |
| **Ultralytics Construction-PPE** | реал + часть сгенерирована | helmet, vest, gloves, boots, goggles, Person, no_*, forklift | 1 000 изобр., 14 863 рамки | CC BY 4.0 | да | train СИЗ (уже в работе) | В |
| **SHEL5K** | реал (из Kaggle hard-hat-detection) | helmet, head with helmet, person with helmet, head, person no helmet, face | 5 000 изобр., 75 578 меток | CC BY 4.0 (но исходник — Kaggle, его лицензия не проверена) | да*, цепочка прав открыта | train каски | С |
| SFCHD | реал, 2 химзавода (по статье — камеры наблюдения, 40 сцен) | Person, Safety Helmet, Safety Clothing, Other Clothing, Head, Blurred* | 12 373 изобр., ~50 558 объектов | **не указана**, файла LICENSE нет | неясно | только после письма авторам; ценен как реальная CCTV | С |
| SH17 | реал (Pexels) | 17 классов СИЗ и частей тела | 8 099 изобр., 75 994 объекта | CC BY-NC-SA 4.0 | нет | eval | В |
| SHWD | веб (Google/Baidu) + SCUT-HEAD | hat, person(голова без каски) | 7 581 изобр. | метка MIT, но изображения собраны из поиска | рискованно | не брать для продукта | В (факты), лиц. — открытый вопрос |
| GDUT-HWD | реал | каски по цвету | — | не найдена (только страница Roboflow) | неясно | нет | Н |
| MOCS | реал, 174 стройки | 13 классов (рабочие, техника) | 41 668 изобр. | CC BY-NC 4.0, запрет передачи, по форме | нет | eval | С |
| SODA (стройка) | реал | 15 классов (рабочие, материалы, техника) | 19 846 изобр., 286 201 объект | не найдена | неясно | нет | Н |
| Roboflow Universe (forklift / pallet / warehouse) | разное | forklift, person, pallet… | от сотен до ~9 000 изобр. | у каждого проекта своё поле лицензии; происхождение кадров обычно не описано; страницы не открылись (403) | по проекту | только с проверкой каждого проекта | Н |
| Multispectral forklift (Sensors 2022) | реал, камеры на погрузчике (RGB+тепло) | пешеходы | 19.4 тыс. кадров, 20.2 тыс. пешеходов | доступность и лицензия не найдены | неясно | нет | Н |
| iSafetyBench (2025) | реал, «real-world industrial settings» | 98 обычных + 67 опасных действий | 1 100 клипов | статья CC BY 4.0, лицензия данных не указана | неясно | eval VLM-проверки | Н |

## 3. Действия во времени

### 3а. Модели позы
| Модель | Код | Веса | Данные обучения весов | Скорость (из источника) | Ув. |
|---|---|---|---|---|---|
| RTMPose (MMPose) | Apache-2.0 | отдельная лицензия весов не указана | AIC+COCO или Body8 (AI Challenger, COCO, CrowdPose, MPII, sub-JHMDB, Halpe, PoseTrack18) | RTMPose-m 2.29 мс (TRT-FP16, GTX 1660Ti, только поза), COCO AP 75.8 | В |
| RTMO (MMPose, однопроходная) | Apache-2.0 | не указана | COCO, CrowdPose или body7 | RTMO-l 19.1 мс (V100, ONNXRuntime), COCO AP 0.724 (COCO) / 0.748 (body7) | В |
| ViTPose / ViTPose++ | Apache-2.0 | не указана | COCO, AIC, MPII, AP-10K, APT-36K, WholeBody (+CrowdPose) | — | В |
| DWPose | Apache-2.0 | не указана | COCO + UBody | — | В |
| YOLO-pose (Ultralytics) | AGPL-3.0 | AGPL-3.0 | COCO | — | В (из THIRD_PARTY_LICENSES.md) |

MMPose: последний релиз v1.3.0 (01.2024) — проект живой, но новых версий давно нет.

### 3б. Модели действий
| Модель | Код | Веса / предобучение | Вывод | Ув. |
|---|---|---|---|---|
| ST-GCN, CTR-GCN, PoseC3D (pyskl) | Apache-2.0 | NTU RGB+D / Kinetics и др.; **NTU: только академические исследования, коммерция запрещена «in any form», нужен вузовский e-mail и научрук** | pyskl «currently not maintained» (последняя запись 2023-03-20). Веса NTU для продукта не брать; архитектуры — обучать на своих данных | В |
| MMAction2 | Apache-2.0 (как семейство OpenMMLab; страницу отдельно не открывал) | Kinetics и др. | замена pyskl для скелетных моделей | С |
| X3D / MViT (PySlowFast) | Apache-2.0 | Kinetics (лицензия весов не указана) | лёгкий видеоклассификатор | В (код) |
| MoViNet | Apache-2.0 | Kinetics-600 / 400; потоковые A0–A5 | подходит для потока, но Kinetics | В |
| VideoMAE v1 | **CC BY-NC 4.0** | — | исключить | В |
| VideoMAE V2 | MIT | на HF тег apache-2.0, карточка пустая; состав предобучения не проверен | возможен, вопрос Kinetics/данных | С |
| InternVideo2 | Apache-2.0 | HF: тег apache-2.0, доступ после согласия делиться данными и «not… cause harm to human subjects» | тяжёлый, вопрос данных | С |
| TimeSformer | **CC BY-NC 4.0** | — | исключить | В |
| Qwen3-VL 2B/4B/8B/32B (VLM) | Apache-2.0 (карточка 8B) | — | локальная проверка кандидатов | С |

**Kinetics:** официального текста лицензии не нашёл (README на S3 и страница DeepMind его не содержат); вторичные
источники расходятся — CC BY 4.0 / CC BY-NC 4.0 / «не указана»; видео — ролики YouTube, права у авторов. **Н.**

### 3в. Наборы действий
| Набор | Реал? | Что | Объём | Лицензия | Коммерция | Годен для «ложных в час»? | Ув. |
|---|---|---|---|---|---|---|---|
| UR Fall | постановка, дом | падения + быт | 70 последовательностей (30 падений) | CC BY-NC-SA 4.0 | нет | нет (короткие) | С |
| Le2i | постановка | падения | — | CC BY-NC-SA 3.0 (по OmniFall) | нет | нет | С |
| CAUCAFall | постановка, дом, «неконтролируемые» условия | 5 видов падений, 5 бытовых | 10 субъектов | CC BY 4.0 по OmniFall и Roboflow; поле на Mendeley не увидел | да* | нет | С |
| OOPS | реал, ролики неудач | случайные падения | — | CC BY-NC-SA 4.0 (по OmniFall) | нет | нет | С |
| OmniFall (сборник) | постановка + синтетика + «в дикой природе» | 16 классов, покадрово | ~80 ч / 15 тыс. видео (в статье и 80, и 82 ч) | HF: тег cc-by-nc-4.0 и текст CC BY-NC-SA 4.0; части — с разрешения авторов | нет | частично | С |
| RWF-2000 | реал, CCTV с YouTube | драка / нет | 2 000 клипов ≤ 5 с | без одобрения лаборатории — не изменять, не распространять, не для коммерции; видео сейчас не выкладываются | нет | нет | В |
| UBI-Fights | реал | 216 драк, 784 нормальных | 1 000 видео, 640×360, 30 fps | не найдена; сайт недоступен (ECONNREFUSED) | неясно | частично (есть длинные нормальные) | Н |
| Hockey / Movies | НХЛ / фильмы | драка / нет | 1 000 и 200 клипов | не найдена; исходник — чужой контент | нет | нет | Н |
| UCF-Crime | реал, YouTube/LiveLeak | 13 аномалий (в т.ч. shoplifting) + 950 нормальных | 1 900 видео, 128 ч; покадровые метки только в тесте (290 видео) | официальной нет; зеркала HF пишут CC0 (не подтверждено) | неясно | частично (нормальные видео есть, но камеры и сцены случайные) | С |
| DCSASS | производный от UCF-Crime | — | — | не найдена | неясно | нет | Н |
| PoseLift | реал, CCTV магазина (6 камер) | 43 кражи, 112 обычных покупок; только позы, без видео | 153 видео | репозиторий Apache-2.0; по коммерции — invent@charlotte.edu | неясно | частично | С |
| Shoplifting 2022 (MNNIT) | постановка в лаборатории | кража / нет | — | на странице не увидел | неясно | нет | Н |
| NWPU Campus | реал (постановка аномалий) | 43 сцены, 28 типов аномалий | 16 ч | «academic research only… non-commercial» | нет | да (нормальные часы) | С |
| ShanghaiTech Campus | реал | 13 сцен | 437 видео | BSD-2 только по anomalib (вторично) | неясно | да | Н |
| CHAD | см. раздел 1 | падение, драка, кража и др. | ~10.6 ч (расчёт) | Apache-2.0 значок, коммерция — по письму | неясно | **да** (нормальные кадры, неподвижные камеры) | С |

---

## 4. Рекомендации

### 4.1. Бенчмарк событий на спокойных сценах (2–3 набора)
1. **VIRAT Ground 2.0** — основной «третий набор». Реальные неподвижные камеры, 11 сцен (тест по сценам, как и сейчас),
   треки почти всех движущихся. Правила: вход/выход в зону, линия, «в зоне N с» по людям. Стоящие машины размечены не всегда —
   брать правила только по людям или добавить зоны «не размечено». Минусы: ~8.5 ч, день, без ИК. **Нужно решение владельца:
   соглашение подписывает каждый пользователь, передавать данные нельзя, при расторжении — уничтожить и производные.**
2. **PersonPath22** — проверка на большем числе мест и в разную погоду, включая ночь; только внутренне (CC BY-NC 4.0),
   как сейчас UA-DETRAC.
3. **MEVA** — «ложные в сутки» на часах без событий (ночь не подтверждена, тепловизор есть), CC BY 4.0. Протокол: прогнать
   пайплайн по N часам, каждую тревогу разобрать вручную (часть — без Claude, по правилу этапа А). Полнота не меряется.
   Событие `person_enters_scene_through_structure` можно взять как эталон для линии у двери.

### 4.2. Обучение детектора склада
1. **Все train-сцены MTMC_Tracking_2026 (000–019) + 2025 + 2024**, проверка — на здании, которого не было в обучении (по карте).
   В 2026 уже 901 человек, 121 погрузчик, 115 тележек против 6/5/3 в нашем текущем обучении; Cosmos Transfer должен
   уменьшить синтетичность. CC BY 4.0.
2. **LOCO** (CC0, реальные погрузчики, тележки, паллеты) — реальный вид техники; людей добирать из других источников
   (синтетика NVIDIA, Construction-PPE).
3. **Construction-PPE + SHEL5K** (CC BY 4.0) для касок и жилетов.
   **Реальная проверка:** кадры **Safe and Unsafe Behaviours** (настоящая CCTV завода, CC BY 4.0) доразметить и держать как
   отложенный тест «чужого места». Учить на нём нельзя — всего 2 камеры.

### 4.3. Подход к действиям (офлайн, GPU)
**Рекомендация: детектор → трекер → поза (RTMPose-m или RTMO) → правила-автоматы по треку и позе → дедупликация →
проверка кандидата VLM (локальная Qwen3-VL/Qwen2.5-VL, Apache-2.0, или Claude).** Почему:
- Цель ≤ 2–3 ложных в сутки меряется на длинных часах. Почти все наборы падений и драк — короткие обрезанные клипы
  (RWF ≤ 5 с, Hockey 50 кадров), по ним ложных в час не посчитать. Правила не требуют обучения на чужих клипах, их
  ошибки разбираются по кадрам — так же, как сейчас с трекером.
- Разрыв «постановка → жизнь» большой: VideoMAE, обученный только на CMDFall, — F1 падений 93.0% в своём домене и 52.3% на
  реальных роликах; лучший вариант (постановка + синтетика) — 65.6% (OmniFall). Готовый классификатор на постановочных
  данных так же не перенесётся, как не перенёсся детектор склада.
- VLM как второй этап имеет смысл для редких кандидатов, а не для всего потока: компактные VLM на клипах UCF-Crime дают
  ROC-AUC 0.81–0.90 без дообучения и ~0.92 после LoRA при 2.4–32.7 с на клип на RTX 4060 Ti (бенчмарк 2026). Долю ложных
  тревог в час эта работа не мерила — проверить на нашем бенчмарке (этап Б).
- Скелетный классификатор (CTR-GCN/PoseC3D, код Apache-2.0) — позже, когда наберутся отметки «верно / ложно» со своих
  камер; веса NTU не использовать (запрет коммерции). Свидетельство, что скелет переносится лучше RGB, **слабое**:
  прямого сравнения на камерах наблюдения я не нашёл, а препринты показывают и сильные падения скелетных моделей вне домена.
- Для замера: CHAD (падения, драки, кражи на неподвижных камерах, ~10.6 ч, внутренне) и нормальные часы MEVA для ложных.

Уверенность в рекомендации: **средняя** — она опирается на лицензии (В) и на косвенные данные о переносе (С); прямого
сравнения подходов по «ложным в час» в литературе не нашёл.

## 5. Противоречия и пробелы
- **MEVA, объём:** статья WACV 2021 — 144 ч разметки, из них 22 ч публичны; сайт — 64 + 120.2 ч публичной разметки
  (сайт новее). Видео: сайт — 328 ч (12.2019), статья — «over 9300 hours» собрано, viratdata.org — «more than 250 hours».
- **MEVA, треки:** только на время участия в действии. Брать её как эталон для зон/линий без доразметки нельзя.
- **NVIDIA 2026, реальные сцены:** «ground truth withheld» и тут же «labeled evaluation window» — неясно, появится ли GT.
- **CAUCAFall:** CC BY 4.0 только во вторичных источниках. **UCF-Crime:** CC0 в зеркалах, официального текста нет.
  **OmniFall:** два разных NC-тега. **SOMPT22:** CC BY 4.0 (аннотации) против CC BY-NC-SA 4.0 у агрегаторов.
- **Safe and Unsafe Behaviours:** у статьи в источниках два DOI (…110791 у авторов, …110756 на HF).
- **LOCO:** README — своя съёмка; одна поисковая выдача упоминает Flickr. Верю README, но проверить по статье.
- Не нашёл: длительность PersonPath22; лицензии SODA, GDUT-HWD, UBI-Fights, Hockey/Movies, DCSASS, SFCHD; официальную
  лицензию Kinetics; реального видео склада с треками.
- Сайты PETS 2009 и UBI-Fights 2026-12-12 не открылись; GitLab Kitware отдаёт 403 (определения MEVA прочитаны по
  прямой ссылке на PDF).

## 6. Открытые юридические вопросы (до продажи — к юристу)
1. **VIRAT:** кто подписывает соглашение (оно требует подписи каждого пользователя); считаются ли обученные модели
   «производными», которые надо уничтожить при расторжении.
2. **NC-наборы во внутренней оценке** (PersonPath22, UA-DETRAC, MOT, CHAD): является ли внутренний замер коммерческого
   продукта «коммерческим использованием». Публикация чисел в маркетинге — почти наверняка да.
3. **Веса позы:** код Apache-2.0, но веса обучены на смесях (AI Challenger, PoseTrack, Halpe, MPII, COCO с изображениями
   Flickr). Лицензию весов MMPose не указывает. Чище — модели только на COCO или своё дообучение.
4. **Kinetics/YouTube** в предобучении X3D, MoViNet, VideoMAE V2, InternVideo2 — тот же вопрос, что с ImageNet в
   `THIRD_PARTY_LICENSES.md`.
5. **CC BY 4.0 не передаёт права на приватность и образ** (текст лицензии MEVA): лица людей в демо и материалах —
   по GDPR/местному праву, нужно маскирование.
6. **SHEL5K / SHWD / Roboflow:** лицензия набора не гарантирует права на исходные изображения (Kaggle-источник,
   поисковики, неизвестные загрузчики).

## 7. Что проверить дальше
1. Решение владельца по соглашению VIRAT; после подписи — проверить полноту треков на 2–3 клипах (сколько людей без рамки).
2. Формат разметки MEVA (KPF/JSON) и есть ли сцены ночью — открыть `MEVA_Annotation_JSON.pdf` и README KF1.
3. Длительность и долю неподвижных камер PersonPath22 — по статье ECCV 2022.
4. Письма: UNC Charlotte (CHAD, PoseLift — коммерция), авторам SFCHD (лицензия), Mendeley CAUCAFall (поле лицензии).
5. Перед обучением на NVIDIA 2024/2025 — проверить, не пересекаются ли здания (карты) с нашими тестовыми 000/006/020.
6. Бенчмарк VLM-проверки на нашем наборе: доля снятых фантомов и рост пропусков (этап Б плана).

## 8. Источники (открыты 2026-12-12)
**Видео наблюдения**
- MEVA: https://mevadata.org/ ; лицензия https://mevadata.org/resources/MEVA-data-license.txt ; статья WACV 2021 https://ar5iv.labs.arxiv.org/html/2012.00914 (arXiv 2012.00914) ; определения разметки (06.2020) https://gitlab.kitware.com/meva/meva-data-repo/-/raw/40f68e52b0affbdceb31f0f61417433863ffdc8b/documents/MEVA-Annotation-Definitions.pdf
- VIRAT: https://viratdata.org/ ; соглашение https://viratdata.org/resources/VIRAT-Video-Data-Set-Protection-Agreement-1-4-11.pdf ; описание Release 2.0 (2011) https://data.kitware.com/api/v1/file/56f581c88d777f753209c9ce/download
- PersonPath22: https://amazon-science.github.io/tracking-dataset/personpath22.html ; https://registry.opendata.aws/person-path-22/ ; https://arxiv.org/abs/2211.02175
- CHAD: https://github.com/TeCSAR-UNCC/CHAD ; https://arxiv.org/abs/2212.09258
- MOT17 https://motchallenge.net/data/MOT17/ ; MOT20 https://motchallenge.net/data/MOT20/ ; DanceTrack https://github.com/DanceTrack/DanceTrack
- WILDTRACK https://www.epfl.ch/labs/cvlab/data/data-wildtrack/ ; MMPTRACK https://iccv2021-mmp.github.io/subpage/dataset.html
- SOMPT22 https://sompt22.github.io/ ; Oxford Town Centre https://www.exposing.ai/oxford_town_centre/ ; LLVIP https://github.com/bupt-ai-cz/LLVIP
- AI City: форма запроса https://docs.google.com/forms/d/e/1FAIpQLSdOVC33d-R23PCuBdSsmo08e-98HiDLykhIIAzryjzjYoilVQ/viewform ; Track 1 2026 https://www.aicitychallenge.org/2026-track1/
- NVIDIA PhysicalAI-SmartSpaces https://huggingface.co/datasets/nvidia/PhysicalAI-SmartSpaces (последнее обновление 2026-07-27)

**Склад / СИЗ**
- LOCO https://github.com/tum-fml/loco ; Safe and Unsafe Behaviours https://data.mendeley.com/datasets/xjmtb22pff/1 (06.2024), статья https://doaj.org/article/ee21962d4e0340ff89ee2cfb5140d06f
- Construction-PPE https://docs.ultralytics.com/datasets/detect/construction-ppe/ ; SHEL5K https://data.mendeley.com/datasets/9rcv8mm682/4 (02.2022)
- SFCHD https://github.com/lijfrank-open/SFCHD-SCALE ; SH17 https://github.com/ahmadmughees/SH17dataset ; SHWD https://github.com/njvisionpower/Safety-Helmet-Wearing-Dataset
- MOCS (форма) https://www.wjx.cn/vm/wWGwSOc.aspx ; SODA https://arxiv.org/abs/2202.09554 ; GDUT-HWD https://universe.roboflow.com/gduthwd/gdut-hwd
- Multispectral forklift https://www.ncbi.nlm.nih.gov/pmc/articles/PMC9608680/ ; iSafetyBench https://arxiv.org/abs/2508.00399

**Поза и действия**
- MMPose https://github.com/open-mmlab/mmpose ; RTMPose https://github.com/open-mmlab/mmpose/tree/main/projects/rtmpose ; RTMO https://github.com/open-mmlab/mmpose/tree/main/projects/rtmo
- ViTPose https://github.com/ViTAE-Transformer/ViTPose ; DWPose https://github.com/IDEA-Research/DWPose
- pyskl https://github.com/kennymckormick/pyskl ; NTU RGB+D https://rose1.ntu.edu.sg/dataset/actionRecognition/
- PySlowFast https://github.com/facebookresearch/SlowFast ; MoViNet https://github.com/tensorflow/models/tree/master/official/projects/movinet
- VideoMAE https://github.com/MCG-NJU/VideoMAE ; VideoMAE V2 https://github.com/OpenGVLab/VideoMAEv2 , https://huggingface.co/OpenGVLab/VideoMAE2
- InternVideo https://github.com/OpenGVLab/InternVideo , https://huggingface.co/OpenGVLab/InternVideo2-Stage2_1B-224p-f4 ; TimeSformer https://github.com/facebookresearch/TimeSformer
- Kinetics: https://github.com/cvdfoundation/kinetics-dataset (лицензии не содержит)
- Qwen3-VL: https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct ; техотчёт https://arxiv.org/abs/2511.21631
- Компактные VLM на UCF-Crime (2026): https://arxiv.org/html/2603.13306
- Падения: UR Fall https://fenix.ur.edu.pl/~mkepski/ds/uf.html ; CAUCAFall https://data.mendeley.com/datasets/7w7fccy7ky ; OmniFall https://arxiv.org/html/2505.19889v2 , https://huggingface.co/datasets/simplexsigil2/omnifall
- Драки: RWF-2000 https://github.com/mchengny/RWF2000-Video-Database-for-Violence-Detection ; UBI-Fights https://socia-lab.di.ubi.pt/EventDetection (не открылся) ; Hockey https://academictorrents.com/details/38d9ed996a5a75a039b84cf8a137be794e7cee89
- Кражи/аномалии: UCF-Crime https://www.crcv.ucf.edu/projects/real-world/ , https://ar5iv.labs.arxiv.org/html/1801.04264 ; PoseLift https://github.com/TeCSAR-UNCC/PoseLift ; Shoplifting 2022 https://data.mendeley.com/datasets/r3yjf35hzr ; NWPU Campus https://campusvad.github.io ; ShanghaiTech https://svip-lab.github.io/dataset/campus_dataset.html
- Ключевые точки при окклюзии (2026): https://arxiv.org/abs/2607.15400

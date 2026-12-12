# Классификация, локальный верификатор событий, сегментация: модели, лицензии, доказательства

Дата исследования: 2026-12-12. Все факты взяты из первоисточников по ссылкам (список в конце). Уровень уверенности:
**В** — высокая (первоисточник прочитан, формулировка однозначна), **С** — средняя (первоисточник косвенный, неполный
или это наш вывод из нескольких фактов), **Н** — низкая (оценка, расчёт или мнение; надо проверять замером).
Это не юридическая консультация: в разделе «Открытые юридические вопросы» перечислено, что надо отдать юристу.

## Коротко

- **A (классификация).** Оставить дообучение CNN как базовую линию и добавить второй режим: замороженная foundation-модель,
  а поверх неё логистическая регрессия или маленький MLP. По лицензиям самые чистые SigLIP 2 и Perception Encoder (Apache-2.0, данные без ImageNet), по
  качеству признаков самая проверенная DINOv2 (Apache-2.0, но в её обучающих данных есть ImageNet-22k). Выигрыш
  «замороженных признаков» на наших данных не гарантирован: на промышленных данных DINOv3 в замороженном режиме «no
  clear advantage» (2605.23472). Значит, решать замером.
- **B (верификатор).** Начать с самого простого: эмбеддинги замороженного энкодера (кропы 3–5 кадров плюс кадр контекста),
  к ним среднее и максимум по времени, тип правила и геометрия трека; сверху логистическая регрессия с весами классов. Затем
  калибровка (temperature или Platt) и два порога, которые подбираются по кривой risk–coverage на отложенной
  выборке с доверительной границей. Обучается за секунды, не нужен GPU, обновлять можно на каждом объекте.
- **C (сегментация).** Сначала дешёвый шаг на текущем U-Net: составной loss (CE/Dice плюс Lovász или Tversky) и
  copy-paste-аугментация. Потом сравнить двух кандидатов: **SAM2-UNet** (энкодер Hiera из SAM 2, Apache-2.0) и
  **DINOv2-S/14 плюс лёгкий декодер** (Apache-2.0). SegFormer с весами NVIDIA не брать, потому что они некоммерческие.

---

## 1. Лицензии весов torchvision и timm (вопрос 2)

| Источник | Точная формулировка | Уверенность |
|---|---|---|
| torchvision, «General information on pre-trained weights» ([docs](https://docs.pytorch.org/vision/stable/models.html)) | «The pre-trained models provided in this library may have their own licenses or terms and conditions derived from the dataset used for training. It is your responsibility to determine whether you have permission to use the models for your use case.» Про коммерческое использование прямо ничего не сказано. | В |
| timm, README, раздел про лицензии весов ([repo](https://github.com/huggingface/pytorch-image-models)) | «ImageNet was released for non-commercial research purposes only… It's not clear what the implications of that are for the use of pretrained weights from that dataset… one should assume that the original dataset license applies to the weights. It's best to seek legal advice if you intend to use the pretrained weights in a commercial product.» Последний релиз в README: 1.0.32, 2026-12-08. | В |
| Условия доступа к ImageNet (зеркало соглашения на HF: [imagenet-1k README](https://huggingface.co/datasets/imagenet-1k/blob/main/README.md); оригинал [image-net.org/accessagreement](https://image-net.org/accessagreement) с нашей стороны не открылся, ECONNREFUSED) | «Researcher shall use the Database only for non-commercial research and educational purposes.» Про обученные модели в соглашении ничего нет. | В (текст), С (что это значит для весов) |

**Вывод (С).** Ни torchvision, ни timm не дают разрешения на коммерческое использование весов, обученных на ImageNet, и
перекладывают решение на пользователя. Это относится и к ResNet18, и к MobileNetV3, и к EfficientNet, и к ConvNeXt с весами
ImageNet. То же касается энкодеров smp, которые скачиваются из timm. Наша запись в `docs/THIRD_PARTY_LICENSES.md`
верна.

## 2. Кандидаты для A и B: лицензии, доказательства, стоимость, ONNX

### 2.1 Лицензии кода и весов

| Кандидат | Код | Веса | Данные предобучения (коротко) | Уверенность |
|---|---|---|---|---|
| ResNet18 / MobileNetV3 / EfficientNet / ConvNeXt-T (torchvision) | BSD-3 | «may have their own licenses» → условия ImageNet, некоммерческие | ImageNet-1k | В |
| **DINOv2** (S/B/L/g) | Apache-2.0 | Apache-2.0: «DINOv2 code and model weights are released under the Apache License 2.0» ([repo](https://github.com/facebookresearch/dinov2)). Исключение: XRay-DINO и Cell-DINO под некоммерческими лицензиями | LVD-142M, в которой ImageNet-22k включён «as is» (14 197 086 изображений) и ещё используется для retrieval ([статья, табл. 15](https://arxiv.org/html/2304.07193v2)) | В |
| **DINOv3** (ViT-S/S+/B/L/H+/7B, ConvNeXt-T/S/B/L) | DINOv3 License | DINOv3 License ([repo](https://github.com/facebookresearch/dinov3), [LICENSE.md](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md)). Лицензия бесплатная, без ограничений по числу пользователей. Коммерческое использование прямо не запрещено, но и прямо не названо. Запрещены ITAR, военные цели, шпионаж, оружие. При распространении производных нужно прикладывать текст соглашения. Meta может менять соглашение в одностороннем порядке. Скачивание с сайта Meta по запросу доступа | LVD-1689M (состав мы не проверяли) | В (текст), С (как трактовать) |
| **SigLIP / SigLIP 2** | Apache-2.0 (big_vision / transformers) | Apache-2.0 в метаданных HF ([siglip2-base](https://huggingface.co/google/siglip2-base-patch16-224), [siglip-base](https://huggingface.co/google/siglip-base-patch16-224)) | WebLI (внутренний датасет Google) | В |
| **Perception Encoder** (PE-Core T/S/B/L/G, PE-Spatial, PE-Lang) | Apache-2.0 | Apache-2.0 (бейдж и LICENSE.PE в [repo](https://github.com/facebookresearch/perception_models); [PE-Core-S16-384](https://huggingface.co/facebook/PE-Core-S16-384): apache-2.0). Модели PLM идут под отдельной FAIR Research License | на карточке источники данных не названы | В (лицензия), Н (данные) |
| **C-RADIOv3 / v4** | см. repo | NVIDIA Open Model License: «Models are commercially usable». Модели с префиксами `RADIO` и `E-RADIO` идут под NSCL, она некоммерческая ([repo](https://github.com/NVlabs/RADIO), [лицензия](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/), [C-RADIOv4-SO400M](https://huggingface.co/nvidia/C-RADIOv4-SO400M)) | дистиллирована из SigLIP2-g, DINOv3-7B и SAM3 | В |
| **OpenCLIP** (LAION-2B, DataComp) | MIT ([LICENSE](https://github.com/mlfoundations/open_clip/blob/main/LICENSE)) | в метаданных MIT, но в карточке модели написано: «**Any** deployed use case of the model - whether commercial or not - is currently out of scope» и «Surveillance and facial recognition… always out-of-scope» ([LAION-2B B/32](https://huggingface.co/laion/CLIP-ViT-B-32-laion2B-s34B-b79K), [DataComp L/14](https://huggingface.co/laion/CLIP-ViT-L-14-DataComp.XL-s13B-b90K)). LAION-5B снимали с доступа 19.12.2023 из-за ссылок на CSAM, а Re-LAION-5B выпущен для исследований ([LAION](https://laion.ai/blog/relaion-5b/)) | LAION-2B / DataComp-1B | В |
| **EVA / EVA-02** | MIT ([repo](https://github.com/baaivision/EVA)) | лицензия весов в README не указана | — | Н |

**Вывод по лицензиям (С).** Для продукта, который по сути делает видеоаналитику на объекте, OpenCLIP на LAION и DataComp
не подходит: карточка прямо выносит «deployed» и «surveillance» за рамки допустимого. С наименьшими оговорками
можно взять SigLIP 2 и PE (Apache-2.0, ImageNet в данных не заявлен) и C-RADIOv4 (коммерческая лицензия NVIDIA,
но есть guardrail-клаузула и вопрос о лицензиях учителей). DINOv2 под Apache-2.0, но в её данных есть
ImageNet-22k, так что вопрос «что значит ImageNet для весов» к ней формально тоже относится.

### 2.2 Доказательства качества: замороженные признаки или дообучение

| Факт | Источник | Уверенность |
|---|---|---|
| Авторы DINOv2 пишут, что её признаки «surpass the best available all-purpose features, OpenCLIP» на большинстве бенчмарков и годятся «without finetuning» | [arXiv 2304.07193](https://arxiv.org/abs/2304.07193) | В |
| Линейная проба на 12 fine-grained датасетах, среднее: DINOv2 g/14 92.1, OpenCLIP G/14 91.9, DINOv2 L/14 91.2, B/14 90.1, S/14 87.7 | [статья, табл. 8](https://arxiv.org/html/2304.07193v2) | В |
| Линейная проба на ImageNet: ViT-S/14 81.1 %, B/14 84.5 %, L/14 86.3 % | [repo DINOv2](https://github.com/facebookresearch/dinov2) | В |
| Полное дообучение в среднем даёт на 2 % больше точности in-distribution, но на 7 % меньше out-of-distribution, чем линейная проба. LP-FT (сначала линейная проба, потом дообучение) лучше на 1 % ID и на 10 % OOD, чем полное дообучение | Kumar et al., ICLR 2022, [arXiv 2202.10054](https://arxiv.org/abs/2202.10054) | В |
| Промышленная инспекция (RGB и рентген; сегментация и детекция): в замороженном режиме у DINOv3 «no clear advantage». После полного дообучения на RGB DINOv3 даёт лучшую инициализацию. На рентгене лучше supervised ImageNet | Gharbage et al., CVPR 2026 workshop, [arXiv 2605.23472](https://arxiv.org/abs/2605.23472) | В (факт), С (перенос на наш случай) |
| Battle of the Backbones (>1500 прогонов): «convolutional neural networks pretrained in a supervised fashion on large training sets still perform best on most tasks» | NeurIPS 2023, [arXiv 2310.19909](https://arxiv.org/abs/2310.19909) | В |
| DINOv3 ViT-S/16 (21.6 M параметров): IN-ReaL 87.0, IN-R 60.4, ObjectNet 50.9, ADE20k 47.0 | [timm card](https://huggingface.co/timm/vit_small_patch16_dinov3.lvd1689m) | В |
| Авторы SigLIP 2 пишут, что она лучше SigLIP на всех масштабах; размеры B 86M, L 303M, So400m 400M, g 1B | [arXiv 2502.14786](https://arxiv.org/abs/2502.14786) | В |

**Чего нет.** Мы не нашли прямого сравнения «линейная проба DINOv2/SigLIP против дообученного ResNet18» на
промышленных кадрах объёмом от десятков до тысяч изображений. Данные противоречат друг другу: статья DINOv2 говорит
в пользу замороженных признаков, Battle of the Backbones и 2605.23472 — против. Решение: замер на наших 2–3 проектах
(см. рекомендацию).

### 2.3 Стоимость инференса и экспорт в ONNX

| Модель | Параметры | Вычисления | ONNX | Уверенность |
|---|---|---|---|---|
| MobileNetV3-small | 2.5 M | 0.06 GFLOPS | torchvision → `torch.onnx`, уже работает у нас | В ([torchvision](https://docs.pytorch.org/vision/stable/models.html)) |
| ResNet18 | 11.7 M | 1.81 GFLOPS | уже работает у нас | В |
| EfficientNet-B0 | 5.3 M | 0.39 GFLOPS | timm EfficientNet есть в списке Optimum | В |
| ConvNeXt-T | 28.6 M | 4.46 GFLOPS | ConvNext есть в списке Optimum (transformers) | В |
| DINOv2 ViT-S/14 | 22.1 M | 46.8 GMACs при 518×518 (timm). При 224×224 около 6 GMACs (наш расчёт по числу токенов, сходится с 46.8 при 518) | DINOv2 есть в списке поддерживаемых Optimum | В (518), Н (224) |
| DINOv3 ViT-S/16 | 21.6 M | 6.3 GMACs при 256×256 | **в списке Optimum нет**; timm поддерживает начиная с 1.0.20, transformers с 4.56.0. `torch.onnx.export` вероятно сработает, но мы это не проверяли | В / Н |
| SigLIP / SigLIP 2 B/16 | 86 M (B) | — | SigLIP есть в списке Optimum, SigLIP 2 отдельно не указан | В / С |
| PE-Core B/16 | 0.09 B | — | нет данных | В / Н |
| C-RADIOv4-SO400M | 431 M | — | в карточке ONNX не упомянут, указаны TensorRT и TAO | В |

Список Optimum: [optimum-onnx overview](https://huggingface.co/docs/optimum-onnx/onnx/overview).
Сейчас классификация на CPU ноутбука занимает 20–23 мс (`docs/ARCHITECTURE.md`). ViT-S в 3–4 раза дороже ResNet18
по MAC (Н), поэтому задержку на целевом CPU и на GPU нужно измерить, прежде чем менять умолчание.

## 3. Верификатор событий (B)

### 3.1 Похожие работы

| Работа | Что сделано | Чем полезна нам | Уверенность |
|---|---|---|---|
| NVIDIA VSS, Alert Verification Workflow ([docs](https://docs.nvidia.com/vss/3.1.0/agent-workflow-alert-verification.html), страница версии 3.3.0) | Grounding DINO и правила Behavior Analytics создают кандидатов; VLM (Cosmos Reason) проверяет клип и возвращает `confirmed`, `rejected` или `verification-failed` | Та же схема, что у нас («правило → VLM-проверка»), у крупного вендора. Цифр снижения ложных срабатываний в документации нет | В |
| NoScope (Kang et al., PVLDB 2017, [arXiv 1703.02529](https://arxiv.org/abs/1703.02529)) | Каскад дешёвых «специализированных» моделей для конкретного видео, при неуверенности решение передаётся дорогой эталонной сети. Ускорение 265–15 500× реального времени, точность в пределах 1–5 % от эталона | Обоснование каскада «локальная модель → Claude» на фиксированных камерах | В |
| MULTICAST (Olmos et al., [arXiv 2104.11653](https://arxiv.org/abs/2104.11653)) | Детектор, затем пространственное подтверждение CNN, затем временное подтверждение LSTM: «reduces by 80% the number of false alarms» для пистолетов | Временной контекст в верификации реально снижает ложные срабатывания | В |
| Bou et al., [arXiv 2307.04159](https://arxiv.org/abs/2307.04159) | Слабо контролируемая a-contrario проверка по глубоким признакам поверх любого детектора изменений | Второй этап на признаках, а не на пикселях | В (метод), чисел в абстракте нет |
| Choi et al., [arXiv 2505.15367](https://arxiv.org/abs/2505.15367) | 17 VLM ошибочно считают опасными 31–96 % безопасных сцен | Вердикты Claude нельзя считать истиной: нужен эталон, размеченный людьми | В |
| Zhou, [arXiv 2611.04112](https://arxiv.org/abs/2611.04112) | VLM (Qwen2.5-VL-7B, InternVL3.5-8B) ложно помечают опасными 74 % и 100 % сцен, где рабочий далеко от экскаватора. Присутствие человека влияет сильнее, чем расстояние | Прямо про наш случай «человек рядом с погрузчиком»: для правил близости в признаки верификатора надо добавлять геометрию из трека, а не полагаться только на картинку | В |

### 3.2 Практика: что делать (и на чём это основано)

1. **Вход.** Для каждого из 3–5 кадров берутся кропы участников события с запасом контекста (например, рамка ×1.5–2) и один
   кадр целиком. Каждый кроп прогоняется через замороженный энкодер, по времени берутся среднее и максимум (схема
   TSN: редкая выборка кадров и согласование на уровне ролика, [arXiv 1608.00859](https://arxiv.org/abs/1608.00859)).
   К этому добавляется one-hot тип правила и числовые признаки трека: расстояние между объектами, скорость,
   уверенность детектора, время в зоне. Последнее важно из-за результата 2611.04112. (С: схема наша, опирается на
   TSN и MULTICAST.)
2. **Модель.** Логистическая регрессия или MLP с одним скрытым слоем на сохранённых эмбеддингах. Эмбеддинги
   считаются один раз в момент события и хранятся вместе с кадрами, поэтому переобучение занимает секунды на CPU. Дообучать
   энкодер целиком (или по схеме LP-FT из [2202.10054](https://arxiv.org/abs/2202.10054)) имеет смысл позже, когда будут
   тысячи меток. (С.)
3. **Дисбаланс.** Веса классов или logit adjustment: сдвиг логитов по частоте классов, во время обучения или после
   него ([Menon et al., ICLR 2021](https://arxiv.org/abs/2007.07314)). Метрики — PR-AUC и полнота на настоящих
   событиях, accuracy не годится. (В про метод, С про выбор.)
4. **Калибровка.** Temperature scaling, «surprisingly effective» ([Guo et al., ICML 2017](https://arxiv.org/abs/1706.04599)).
   Для логистической регрессии то же самое делает Platt scaling. Калибровать на отдельной выборке, не на обучающей. (В.)
5. **Каскад и пороги.** Нужны два порога: `p ≥ t_hi` → «настоящее» локально, `p ≤ t_lo` → «ложное» локально,
   всё между ними уходит к Claude или человеку. Пороги подбираются по кривой risk–coverage так, чтобы ошибка автоматических решений была
   ниже целевой с заданной вероятностью. Это selective classification ([Geifman & El-Yaniv, 2017](https://arxiv.org/abs/1705.08500):
   на ImageNet top-5 ошибка 2 % гарантирована с вероятностью 99.9 % при покрытии около 60 %) и Learn-then-Test
   с конечновыборочными гарантиями ([Angelopoulos et al.](https://arxiv.org/abs/2110.01052)). Пропуск настоящего
   события стоит дороже ложной тревоги, поэтому порог «ложное» делаем строже, чем «настоящее». (В про методы, С про асимметрию.)
6. **Проверка переноса на новый объект.** Валидацию делить группами по камере или объекту (leave-one-site-out), не
   случайно: эмбеддинги соседних кадров одного ролика почти одинаковы, и случайное разбиение завысит качество. То же
   самое у нас уже случилось с копиями в сегментации (0.70 → 0.56).
7. **Источник меток.** Вердикты Claude считать шумными метками. Держать эталон, размеченный людьми, и мерить совпадение Claude с ним
   по каждому типу правила (основание: 2505.15367, 2611.04112).

### 3.3 Сколько нужно меток

- **Кривая обучения.** Обучить модель на 25/50/100/200/… метках, аппроксимировать степенной функцией и
  экстраполировать. Figueroa et al. (2012, [PMC3307431](https://pmc.ncbi.nlm.nih.gov/articles/PMC3307431/),
  DOI 10.1186/1472-6947-12-8): обратная степенная кривая с весами; ошибка прогноза RMSE < 0.01 начиная примерно с 200
  точек для аппроксимации, в их задачах хватало 80–560 размеченных примеров. (В про метод, С про перенос.)
- **Сколько нужно для проверки.** «Правило трёх»: если на n автоматических решениях нет ни одной ошибки, верхняя
  95 %-граница частоты ошибок примерно 3/n (Hanley & Lippman-Hand, JAMA 1983, DOI 10.1001/jama.1983.03330370053031;
  пересказ в [Wikipedia](https://en.wikipedia.com/wiki/Rule_of_three_(medicine))). Отсюда: чтобы утверждать «ошибка
  автоматических решений < 1 %», нужно около 300 отложенных событий, решённых локально без ошибок. При ненулевом числе ошибок
  считать границу Клоппера — Пирсона. (В про правило, расчёт наш.)

## 4. Сегментация (C)

### 4.1 Кандидаты

| Кандидат | Код | Веса | Доказательства | Стоимость | ONNX | Уверенность |
|---|---|---|---|---|---|---|
| Наш U-Net + ResNet18 | наш | ImageNet (некоммерческие условия) | mIoU 0.56 на Spill (честное разбиение) | 146 мс на CPU ноутбука | работает | В |
| **SegFormer**, оригинал NVIDIA | NVIDIA Source Code License: «only may be used or intended for use non-commercially», то есть «for research or evaluation purposes only» ([LICENSE](https://github.com/NVlabs/SegFormer/blob/master/LICENSE)) | веса на HF (`nvidia/segformer-*`, `nvidia/mit-b0`): «License: other» со ссылкой на этот же LICENSE ([b0-ade](https://huggingface.co/nvidia/segformer-b0-finetuned-ade-512-512), [mit-b0](https://huggingface.co/nvidia/mit-b0)) | B4: 50.3 mIoU ADE20K при 64 M параметров ([arXiv 2105.15203](https://arxiv.org/abs/2105.15203)) | — | Segformer есть в списке Optimum | В |
| SegFormer в transformers / smp | transformers: Apache-2.0 (С); в smp файл `encoders/mix_transformer.py` идёт под NVIDIA License, «non-commercial use only» ([LICENSES.md](https://github.com/qubvel-org/segmentation_models.pytorch/blob/main/licenses/LICENSES.md)) | без весов NVIDIA остаётся только обучение с нуля | — | — | — | В |
| **DeepLabV3+ (smp)** | smp MIT, декодер DeepLabV3 BSD-3 | энкодеры из timm → условия ImageNet | в smp есть DeepLabV3+, UPerNet, SegFormer, DPT, U-Net++ ([repo](https://github.com/qubvel-org/segmentation_models.pytorch)) | зависит от энкодера | «ONNX export and torch script/trace/compile friendly» | В |
| DeepLabV3 (torchvision) | BSD-3 | веса обучены на подмножестве COCO | mobilenet_v3_large: 60.3 mIoU, 11.0 M, 10.45 GFLOPS; resnet50: 66.4, 42.0 M, 178.72 GFLOPS ([docs](https://docs.pytorch.org/vision/stable/models.html)) | см. слева | работает в torchvision | В |
| **Mask2Former** | большая часть под MIT (Deformable-DETR под Apache-2.0); **репозиторий в архиве с 01.01.2025** ([repo](https://github.com/facebookresearch/Mask2Former)) | лицензия весов в README не указана | — | тяжёлый | в списке Optimum нет (есть MaskFormer) | В |
| **UPerNet (transformers)** | Apache-2.0 (С) | берёт любой backbone (ConvNeXt, Swin); без `from_pretrained` всё инициализируется случайно ([docs](https://huggingface.co/docs/transformers/model_doc/upernet)) | — | — | в списке Optimum нет | В |
| **DINOv2 + голова** | Apache-2.0 | Apache-2.0 | Линейная голова на ADE20K / Cityscapes / VOC: S/14 44.3 / 66.6 / 81.1, с multi-scale 47.2 / 77.1 / 82.6; у OpenCLIP G/14 линейная на ADE20K 39.3 ([табл. 10](https://arxiv.org/html/2304.07193v2)). Головы в репозитории требуют mmcv/mmsegmentation | ViT-S около 6 GMACs при 224 (Н), но для тонких пятен нужно высокое разрешение | DINOv2 есть в Optimum | В / Н |
| DINOv3 + голова | DINOv3 License | DINOv3 License | ViT-S/16: ADE20k 47.0. Код линейной пробы для ADE20K выложен 13.10.2025 ([repo](https://github.com/facebookresearch/dinov3)) | 6.3 GMACs при 256 | не проверено | В / Н |
| **SAM2-UNet** | Apache-2.0 ([repo](https://github.com/WZH0120/SAM2-UNet)) | чекпоинты SAM 2 Apache-2.0 ([sam2](https://github.com/facebookresearch/sam2)) | Энкодер Hiera с адаптерами и U-декодер; авторы сообщают об обходе специализированных SOTA на camouflaged-, salient-, **mirror**- и polyp-сегментации, с пометкой «preliminary» ([arXiv 2408.08870](https://arxiv.org/abs/2408.08870)) | в инструкции Hiera-**Large**, это тяжело; можно ли взять tiny/small, не проверено | не проверено | В / Н |
| SAM 3 / 3.1 | SAM License | SAM License, доступ к весам по запросу; 848 M параметров ([repo](https://github.com/facebookresearch/sam3), [LICENSE](https://github.com/facebookresearch/sam3/blob/main/LICENSE)) | есть код дообучения (`README_TRAIN.md`), семантический режим не описан | 848 M — для edge слишком много | — | В |

**Лицензия SAM (В).** Права «non-exclusive, worldwide, non-transferable and royalty-free». Коммерческое использование
прямо не названо. Запреты: ITAR, «military or warfare purposes», ядерное, шпионаж. Производные принадлежат тому, кто их
создал. При распространении нужно прикладывать текст соглашения. Meta может менять соглашение.

### 4.2 Функции потерь и аугментации для тонких и мелких областей

| Приём | Суть | Источник | Уверенность |
|---|---|---|---|
| Lovász-Softmax | Напрямую оптимизирует IoU, по Jaccard лучше CE | Berman et al., CVPR 2018, [arXiv 1705.08790](https://arxiv.org/abs/1705.08790) | В |
| Tversky | Весами α/β смещает баланс между точностью и полнотой при сильном дисбалансе | Salehi et al., [arXiv 1706.05721](https://arxiv.org/abs/1706.05721) | В |
| Boundary loss | Расстояние между контурами, добавляется к регионным потерям; авторы показывают, что при сильном дисбалансе обучение становится стабильнее | Kervadec et al., MIDL 2019 / MedIA 2021, [arXiv 1812.07032](https://arxiv.org/abs/1812.07032) | В |
| clDice | Сохраняет топологию трубчатых и сетевых структур | Shit et al., CVPR 2021, [arXiv 2003.07311](https://arxiv.org/abs/2003.07311) | В; для пятен разлива, скорее всего, лишний (С) |
| Составные потери | Среди 20 функций потерь ни одна не лучшая везде, составные (Dice + CE / Focal / TopK) ведут себя стабильнее всего | Ma et al., MedIA 2021, DOI 10.1016/j.media.2021.102035 ([arXiv 2005.13449](https://arxiv.org/abs/2005.13449)) | С (вывод взят из пересказа, полный текст не читали) |
| Готовые реализации | В smp есть DiceLoss, JaccardLoss, TverskyLoss(α, β, γ), FocalLoss, LovaszLoss, MCCLoss | [smp losses](https://smp.readthedocs.io/en/latest/losses.html) | В |
| Copy-paste | Случайная вставка объектов «good enough», сильнее всего помогает на редких классах | Ghiasi et al., CVPR 2021, [arXiv 2012.07177](https://arxiv.org/abs/2012.07177) | В; для разливов надо проверить, потому что пятно без отражений и фона выглядит неправдоподобно (Н) |

### 4.3 Кого сравнивать с U-Net

1. **SAM2-UNet** с энкодером Hiera из SAM 2.1. Лицензия Apache-2.0, а SAM 2.1 tiny у нас уже есть. Главный довод: в
   работе есть mirror- и camouflaged-сегментация, а это близко к прозрачной отражающей жидкости на полу. Риски: в
   инструкции Hiera-L, экспорт в ONNX и скорость на CPU надо проверить.
2. **DINOv2-S/14 (заморожен, или LoRA позже) с лёгким декодером в стиле DPT/UPerNet и skip-ветками от мелкого
   CNN-stem**, чтобы вернуть разрешение. Лицензия Apache-2.0 (с оговоркой про ImageNet-22k в данных), лучшие
   доказательства качества плотных признаков среди Apache-моделей, экспорт через Optimum.

Прежде чем запускать обоих: прогнать текущий U-Net с `Dice + Lovász` или `Tversky(α=0.3, β=0.7)` и copy-paste. Это
дешёвый контроль: покажет, сколько из 0.56 даёт функция потерь, а сколько архитектура. Значения α и β — наше
предложение, их надо подбирать. Запасной контроль — DeepLabV3+ из smp: тривиально подключается, но энкодер с весами
ImageNet.

## 5. Рекомендация

**B, что реализовать первым:**
1. При срабатывании правила сохранять эмбеддинги кропов и кадра, считанные **замороженным энкодером** (по умолчанию
   SigLIP 2 B/16 как самый чистый по лицензии; вторым вариантом DINOv2-S/14 для сравнения), плюс тип правила и
   признаки трека.
2. Логистическая регрессия с весами классов. Калибровка на отложенной выборке. Пороги `t_lo` / `t_hi` подбираются по кривой risk–coverage с
   границей Клоппера — Пирсона. Всё, что между порогами, уходит к Claude.
3. Отчёт в UI: покрытие (доля событий, решённых локально), ошибка на отложенном эталоне от людей, кривая обучения
   «сколько ещё меток нужно».
4. Включать локальные решения только после ≥ 300 отложенных событий данного типа правила (по правилу трёх).

**A.** Добавить режим «замороженные признаки + линейная голова» рядом с дообучением CNN и сравнить на 2–3 проектах
с разбиением по камерам. Если разница в пределах шума, по умолчанию брать замороженный режим: он быстрее обучается,
по 2202.10054 устойчивее к сдвигу, а с SigLIP 2 / PE ещё и снимает вопрос ImageNet.

**C.** Сначала функция потерь и аугментации на текущем U-Net, потом SAM2-UNet и DINOv2 + декодер.

## 6. Противоречия и пробелы

- Замороженные foundation-признаки против дообученной CNN: DINOv2 (2304.07193) говорит в пользу признаков,
  Battle of the Backbones (2310.19909) и промышленная статья 2605.23472 — в пользу supervised-CNN или дообучения.
  Прямого теста на нашем объёме данных нет.
- Задержка ViT-S, SigLIP 2 и PE на целевом CPU и GPU не измерена. MAC при 224 для DINOv2-S посчитан нами.
- Экспорт в ONNX для DINOv3, SigLIP 2, PE, Hiera (SAM2-UNet) и C-RADIO не подтверждён первоисточником.
- Сколько ложных срабатываний убирает VLM-верификатор, NVIDIA не публикует. Опубликованные цифры есть только для специализированных систем
  (MULTICAST −80 % ложных тревог).
- Состав данных LVD-1689M (DINOv3) и данных PE мы не проверяли.
- Страница image-net.org с нашей стороны была недоступна, текст соглашения взят с зеркала на HF.

## 7. Открытые юридические вопросы (к юристу до первой продажи)

1. Распространяются ли условия ImageNet («non-commercial research and educational purposes») на дообученные веса,
   которые мы поставляем клиенту: ResNet18, MobileNetV3, энкодеры timm, а также DINOv2 (Apache-2.0, но ImageNet-22k в
   данных)?
2. DINOv3 License и SAM License: допустима ли коммерческая on-prem поставка (прямо не запрещено). Как соблюсти
   «include a copy of this Agreement» в пакете. Чем грозит право Meta менять соглашение в одностороннем порядке. Как проверять
   клиентов на trade-control и военное использование.
3. C-RADIOv4 (NVIDIA Open Model License): что считается «guardrail» для энкодера признаков. Наследует ли модель
   условия учителей (DINOv3 License, SAM License).
4. OpenCLIP на LAION и DataComp: при лицензии MIT карточка выносит «deployed» и «surveillance» за рамки допустимого. Это
   рекомендация или ограничение? Предлагаем не использовать.
5. Вердикты Claude как обучающие метки для локальной модели: проверить, не мешают ли этому коммерческие условия
   Anthropic. Мы их не смотрели, это вне рамок этого исследования.

## 8. Источники

Лицензии и репозитории:
- torchvision, модели и веса: https://docs.pytorch.org/vision/stable/models.html (stable, открыто 2026-12-12)
- timm README: https://github.com/huggingface/pytorch-image-models (релиз 1.0.32, 2026-12-08)
- ImageNet, соглашение (зеркало HF): https://huggingface.co/datasets/imagenet-1k/blob/main/README.md ; оригинал https://image-net.org/accessagreement
- DINOv2: https://github.com/facebookresearch/dinov2 (последнее обновление 2025-12-18)
- DINOv3: https://github.com/facebookresearch/dinov3 ; лицензия https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md
- timm DINOv2-S: https://huggingface.co/timm/vit_small_patch14_dinov2.lvd142m ; DINOv3-S: https://huggingface.co/timm/vit_small_patch16_dinov3.lvd1689m
- SigLIP 2: https://huggingface.co/google/siglip2-base-patch16-224 ; SigLIP: https://huggingface.co/google/siglip-base-patch16-224
- Perception Encoder: https://github.com/facebookresearch/perception_models ; https://huggingface.co/facebook/PE-Core-S16-384
- RADIO: https://github.com/NVlabs/RADIO ; https://huggingface.co/nvidia/C-RADIOv4-SO400M ; NVIDIA Open Model License (ред. 2025-10-24): https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/
- OpenCLIP: https://github.com/mlfoundations/open_clip/blob/main/LICENSE ; https://huggingface.co/laion/CLIP-ViT-B-32-laion2B-s34B-b79K ; https://huggingface.co/laion/CLIP-ViT-L-14-DataComp.XL-s13B-b90K ; Re-LAION-5B (2024-08-30): https://laion.ai/blog/relaion-5b/
- EVA: https://github.com/baaivision/EVA
- SegFormer: https://github.com/NVlabs/SegFormer/blob/master/LICENSE ; https://huggingface.co/nvidia/segformer-b0-finetuned-ade-512-512 ; https://huggingface.co/nvidia/mit-b0
- smp: https://github.com/qubvel-org/segmentation_models.pytorch ; https://github.com/qubvel-org/segmentation_models.pytorch/blob/main/licenses/LICENSES.md ; https://smp.readthedocs.io/en/latest/losses.html
- Mask2Former (архив с 2025-01-01): https://github.com/facebookresearch/Mask2Former
- UPerNet в transformers (v5.27.0): https://huggingface.co/docs/transformers/model_doc/upernet
- SAM 2: https://github.com/facebookresearch/sam2 ; SAM 3: https://github.com/facebookresearch/sam3 , https://github.com/facebookresearch/sam3/blob/main/LICENSE (ред. 2025-11-19)
- SAM2-UNet: https://github.com/WZH0120/SAM2-UNet
- Optimum ONNX: https://huggingface.co/docs/optimum-onnx/onnx/overview
- NVIDIA VSS Alert Verification: https://docs.nvidia.com/vss/3.1.0/agent-workflow-alert-verification.html

Статьи:
- DINOv2, arXiv 2304.07193 (2023, v2 2024): https://arxiv.org/abs/2304.07193
- DINOv3, arXiv 2508.10104 (2025): https://arxiv.org/abs/2508.10104
- SigLIP 2, arXiv 2502.14786 (2025): https://arxiv.org/abs/2502.14786
- LP-FT, Kumar et al., ICLR 2022: https://arxiv.org/abs/2202.10054
- Battle of the Backbones, NeurIPS 2023: https://arxiv.org/abs/2310.19909
- DINOv3 vs ImageNet в промышленной инспекции (2026): https://arxiv.org/abs/2605.23472
- DINOv2 в геологии (2024): https://arxiv.org/abs/2407.18100
- NoScope, PVLDB 2017: https://arxiv.org/abs/1703.02529
- MULTICAST (2021): https://arxiv.org/abs/2104.11653
- Bou et al. (2023): https://arxiv.org/abs/2307.04159
- VLM overreaction (2025): https://arxiv.org/abs/2505.15367
- VLM false alarms, struck-by (2026): https://arxiv.org/abs/2611.04112
- TSN, ECCV 2016: https://arxiv.org/abs/1608.00859
- Logit adjustment, ICLR 2021: https://arxiv.org/abs/2007.07314
- Temperature scaling, ICML 2017: https://arxiv.org/abs/1706.04599
- Selective classification (2017): https://arxiv.org/abs/1705.08500
- Learn then Test (2021–2022): https://arxiv.org/abs/2110.01052
- Figueroa et al. 2012, DOI 10.1186/1472-6947-12-8: https://pmc.ncbi.nlm.nih.gov/articles/PMC3307431/
- Hanley & Lippman-Hand 1983, DOI 10.1001/jama.1983.03330370053031
- SegFormer, NeurIPS 2021: https://arxiv.org/abs/2105.15203
- SAM2-UNet (2024): https://arxiv.org/abs/2408.08870
- Lovász-Softmax, CVPR 2018: https://arxiv.org/abs/1705.08790
- Tversky loss (2017): https://arxiv.org/abs/1706.05721
- Boundary loss, MIDL 2019: https://arxiv.org/abs/1812.07032
- clDice, CVPR 2021: https://arxiv.org/abs/2003.07311
- Loss odyssey, MedIA 2021: https://arxiv.org/abs/2005.13449
- Copy-Paste, CVPR 2021: https://arxiv.org/abs/2012.07177

Старше года и могут устареть: README репозитория SAM 2 (последняя запись 2024-12-11), Mask2Former (архив),
smp (номер версии в README не указан), PE (последняя запись 2025-12-16).

import { useLang } from "./i18n";

const en = {
  "pl.button": "Run pipeline",
  "pl.title": "Run the whole pipeline",
  "pl.sub": "Cognitix runs every automatic step in order and stops only where your decision is needed.",
  "pl.close": "Close",
  "pl.loading": "Loading pipeline status…",
  "pl.step.spec": "Task spec from your words",
  "pl.step.video": "Video uploaded, keyframes selected",
  "pl.step.zone": "Zone drawn on a frame",
  "pl.step.prelabel": "Free local detector labels the sure frames",
  "pl.step.label": "Claude proposes boxes on the remaining frames",
  "pl.step.review": "You review the proposals",
  "pl.step.masks": "Masks made for the reviewed boxes",
  "pl.step.dataset": "Dataset version exported",
  "pl.step.events": "Tracks and events found",
  "pl.step.train": "Model trained on this computer",
  "pl.step.package": "Edge package built and measured",
  "pl.step.done": "Finished",
  "pl.status.done": "done",
  "pl.status.running": "running",
  "pl.status.todo": "automatic",
  "pl.status.waiting_human": "your step",
  "pl.hint.video": "Upload a video (or use the demo) in Describe.",
  "pl.hint.zone": "Draw the zone on a frame in Describe: it defines where events count.",
  "pl.hint.review": "{n} proposals wait for you in Validate.",
  "pl.hint.reviewFirst": "Review at least one frame in Validate.",
  "pl.hint.cost": "Labeling {frames} frames costs about {usd}. Nothing is spent until you approve.",
  "pl.hint.costMax": "Labeling costs about {usd} ({frames} frames), up to {max} if Claude's check of the free detector fails. Nothing is spent until you approve.",
  "pl.open": "Open {stage}",
  "pl.run": "Run",
  "pl.continue": "Continue",
  "pl.approve": "Approve {usd} and run",
  "pl.stop": "Stop",
  "pl.now": "Now: {step}",
  "pl.sub.progress": "{done} of {total}",
  "pl.allDone": "Everything is done: the edge package is ready to download.",
  "pl.toDeploy": "Open Deploy",
  "pl.trainNote": "Training runs until the model stops improving: minutes for a small project, hours for a large photo set.",
  "pl.failed": "The last run stopped: {error}",
} as const;

const ru: Record<keyof typeof en, string> = {
  "pl.button": "Весь конвейер",
  "pl.title": "Запустить весь конвейер",
  "pl.sub": "Cognitix выполняет автоматические шаги по порядку и останавливается только там, где нужно ваше решение.",
  "pl.close": "Закрыть",
  "pl.loading": "Загружаю состояние конвейера…",
  "pl.step.spec": "Спецификация задачи по вашим словам",
  "pl.step.video": "Видео загружено, ключевые кадры выбраны",
  "pl.step.zone": "Зона нарисована на кадре",
  "pl.step.prelabel": "Бесплатный локальный детектор размечает уверенные кадры",
  "pl.step.label": "Claude предлагает рамки на остальных кадрах",
  "pl.step.review": "Вы проверяете предложения",
  "pl.step.masks": "Маски сделаны для проверенных рамок",
  "pl.step.dataset": "Версия датасета выгружена",
  "pl.step.events": "Треки и события найдены",
  "pl.step.train": "Модель обучена на этом компьютере",
  "pl.step.package": "Пакет для устройства собран и замерен",
  "pl.step.done": "Готово",
  "pl.status.done": "готово",
  "pl.status.running": "идёт",
  "pl.status.todo": "автоматически",
  "pl.status.waiting_human": "ваш шаг",
  "pl.hint.video": "Загрузите видео (или возьмите демо) на этапе «Describe».",
  "pl.hint.zone": "Нарисуйте зону на кадре на этапе «Describe»: в ней считаются события.",
  "pl.hint.review": "{n} предложений ждут вас на этапе «Validate».",
  "pl.hint.reviewFirst": "Проверьте хотя бы один кадр на этапе «Validate».",
  "pl.hint.cost": "Разметка {frames} кадров стоит около {usd}. Без вашего подтверждения ничего не тратится.",
  "pl.hint.costMax": "Разметка стоит около {usd} ({frames} кадров), до {max}, если проверка бесплатного детектора не пройдёт. Без вашего подтверждения ничего не тратится.",
  "pl.open": "Открыть: {stage}",
  "pl.run": "Запустить",
  "pl.continue": "Продолжить",
  "pl.approve": "Подтвердить {usd} и запустить",
  "pl.stop": "Остановить",
  "pl.now": "Сейчас: {step}",
  "pl.sub.progress": "{done} из {total}",
  "pl.allDone": "Всё готово: пакет для устройства можно скачать.",
  "pl.toDeploy": "Открыть «Deploy»",
  "pl.trainNote": "Обучение идёт, пока модель улучшается: минуты для маленького проекта, часы для большого набора фото.",
  "pl.failed": "Последний запуск остановился: {error}",
};

export type PlKey = keyof typeof en;

export function usePl(): (k: PlKey, vars?: Record<string, string | number>) => string {
  const lang = useLang();
  return (k, vars) => {
    let s: string = (lang === "ru" ? ru : en)[k];
    if (vars) for (const [a, b] of Object.entries(vars)) s = s.split(`{${a}}`).join(String(b));
    return s;
  };
}

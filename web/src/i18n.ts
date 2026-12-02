import { useSyncExternalStore } from "react";

export type Lang = "en" | "ru";

const en = {
  "nav.home": "All projects",
  "nav.agents": "Agents",
  "nav.keys": "Keys and budget",
  "nav.lang": "Switch language",
  "nav.main": "Navigation",
  "nav.stages": "Stages",
  "stage.describe": "Describe",
  "stage.discover": "Discover",
  "stage.validate": "Validate",
  "stage.train": "Train",
  "stage.deploy": "Deploy",
  "stage.improve": "Improve",
  "hint.describe": "Task and specification",
  "hint.discover": "Keyframes and Claude proposals",
  "hint.validate": "Review labels",
  "hint.train": "Train the model",
  "hint.deploy": "Edge package",
  "hint.improve": "Events and corrections",
  "hint.agents": "Claude agents: audit labels, train and package",
  "ws.claude": "Claude",
  "ws.of": "of",
  "ws.demo": "DEMO DATA: synthetic video",
  "ws.loading": "Opening project…",
  "ws.failed": "Project could not be opened",
  "ws.toHome": "Back to start",
  "agents.title": "Agents",
  "agents.sub": "Claude agents work on this project with tools. Every step, frame and dollar is logged; risky actions wait for your approval.",
  "agents.runAuditor": "Run label auditor",
  "agents.runEngineer": "Run ML engineer",
  "agents.label_auditor": "Label auditor",
  "agents.ml_engineer": "ML engineer",
  "agents.desc.label_auditor": "Looks at the validated frames with their boxes, flags suspicious labels and proposes box fixes. Findings appear in Validate; nothing changes until you apply them.",
  "agents.desc.ml_engineer": "Inspects the dataset, writes and runs the training code on the local CPU, reads the logs, fixes its own errors and builds the ONNX edge package. Running new code requires your approval.",
  "agents.runs": "Runs",
  "agents.noRuns": "No runs yet",
  "agents.noRunsHint": "Start an agent above. Its live log appears here.",
  "agents.apiMissing": "Agents API not available yet",
  "agents.apiMissingHint": "The backend does not expose the agents endpoints yet. This screen will pick them up automatically.",
  "agents.loading": "Loading runs…",
  "agents.selectRun": "Select a run to see its live log.",
  "agents.steps": "steps",
  "agents.cost": "cost",
  "agents.budget": "budget",
  "agents.key": "key",
  "agents.model": "model",
  "agents.effort": "effort",
  "agents.cancel": "Cancel",
  "agents.resume": "Resume",
  "agents.waitingSteps": "Waiting for the first step…",
  "agents.newSteps": "New steps below",
  "agents.input": "Input",
  "agents.output": "Output",
  "agents.show": "Details",
  "agents.hide": "Hide",
  "agents.afterError": "after error",
  "agents.framesSeen": "frames the agent looked at",
  "agents.result": "Result",
  "agents.error": "Error",
  "agents.close": "Close",
  "gate.title": "Approval required",
  "gate.note": "Note to the agent (optional)",
  "gate.approve": "Approve",
  "gate.reject": "Reject",
  "status.queued": "Queued",
  "status.running": "Running",
  "status.waiting_human": "Waiting for you",
  "status.done": "Done",
  "status.failed": "Failed",
  "status.cancelled": "Cancelled",
  "status.interrupted": "Interrupted",
  "kind.thinking": "Thinking",
  "kind.text": "Message",
  "kind.tool_call": "Tool call",
  "kind.tool_result": "Tool result",
  "kind.human": "Human",
  "kind.error": "Error",
  "kind.system": "System",
  "value.title": "Value",
  "value.sub": "Measured on this project. Nothing here is estimated.",
  "value.notMeasured": "not measured",
  "value.acceptance": "Claude boxes accepted without edits",
  "value.boxes": "Claude boxes",
  "value.corrected": "corrected",
  "value.rejected": "rejected",
  "value.added": "added by you",
  "value.costFrame": "Claude cost per frame",
  "value.labelingCost": "labeling total",
  "value.claudeLatency": "Claude per frame",
  "value.localLatency": "Local model per frame",
  "value.fps": "FPS",
  "value.manual": "Manual labeling per frame",
  "value.review": "Review per frame",
  "value.trialFrames": "trial frames",
  "findings.auditor": "Auditor",
  "findings.apply": "Apply fix",
  "findings.dismiss": "Dismiss",
  "findings.open": "open auditor findings",
  "findings.filter": "Show auditor findings",
  "findings.boxLabel": "auditor",
  "findings.flag": "flag",
  "findings.boxFix": "box fix",
} as const;

export type MsgKey = keyof typeof en;

const ru: Record<MsgKey, string> = {
  "nav.home": "Все проекты",
  "nav.agents": "Агенты",
  "nav.keys": "Ключи и бюджет",
  "nav.lang": "Сменить язык",
  "nav.main": "Навигация",
  "nav.stages": "Этапы",
  "stage.describe": "Describe",
  "stage.discover": "Discover",
  "stage.validate": "Validate",
  "stage.train": "Train",
  "stage.deploy": "Deploy",
  "stage.improve": "Improve",
  "hint.describe": "Задача и спецификация",
  "hint.discover": "Ключевые кадры и предложения Claude",
  "hint.validate": "Проверка разметки",
  "hint.train": "Обучение модели",
  "hint.deploy": "Пакет для устройства",
  "hint.improve": "События и исправления",
  "hint.agents": "Агенты Claude: аудит разметки, обучение и сборка пакета",
  "ws.claude": "Claude",
  "ws.of": "из",
  "ws.demo": "ДЕМО-ДАННЫЕ: синтетическое видео",
  "ws.loading": "Открываем проект…",
  "ws.failed": "Проект не открылся",
  "ws.toHome": "На стартовый экран",
  "agents.title": "Агенты",
  "agents.sub": "Агенты Claude работают с проектом через инструменты. Каждый шаг, кадр и доллар записываются; рискованные действия ждут вашего решения.",
  "agents.runAuditor": "Запустить аудитора",
  "agents.runEngineer": "Запустить ML-инженера",
  "agents.label_auditor": "Аудитор разметки",
  "agents.ml_engineer": "ML-инженер",
  "agents.desc.label_auditor": "Просматривает проверенные кадры с рамками, помечает подозрительные и предлагает исправления. Находки появятся на этапе «Проверка»; ничего не меняется, пока вы их не примените.",
  "agents.desc.ml_engineer": "Изучает датасет, пишет и запускает код обучения на локальном CPU, читает логи, сам исправляет ошибки и собирает ONNX-пакет. Запуск нового кода требует вашего одобрения.",
  "agents.runs": "Запуски",
  "agents.noRuns": "Запусков пока нет",
  "agents.noRunsHint": "Запустите агента выше — здесь появится его живой журнал.",
  "agents.apiMissing": "API агентов пока недоступен",
  "agents.apiMissingHint": "Backend ещё не отдаёт эндпоинты агентов. Экран подхватит их автоматически.",
  "agents.loading": "Загружаем запуски…",
  "agents.selectRun": "Выберите запуск, чтобы увидеть живой журнал.",
  "agents.steps": "шагов",
  "agents.cost": "стоимость",
  "agents.budget": "бюджет",
  "agents.key": "ключ",
  "agents.model": "модель",
  "agents.effort": "усилие",
  "agents.cancel": "Остановить",
  "agents.resume": "Продолжить",
  "agents.waitingSteps": "Ждём первый шаг…",
  "agents.newSteps": "Новые шаги ниже",
  "agents.input": "Вход",
  "agents.output": "Выход",
  "agents.show": "Подробнее",
  "agents.hide": "Скрыть",
  "agents.afterError": "после ошибки",
  "agents.framesSeen": "кадры, которые смотрел агент",
  "agents.result": "Результат",
  "agents.error": "Ошибка",
  "agents.close": "Закрыть",
  "gate.title": "Нужно ваше решение",
  "gate.note": "Комментарий агенту (необязательно)",
  "gate.approve": "Одобрить",
  "gate.reject": "Отклонить",
  "status.queued": "В очереди",
  "status.running": "Работает",
  "status.waiting_human": "Ждёт вас",
  "status.done": "Готово",
  "status.failed": "Ошибка",
  "status.cancelled": "Остановлен",
  "status.interrupted": "Прерван",
  "kind.thinking": "Размышление",
  "kind.text": "Сообщение",
  "kind.tool_call": "Вызов инструмента",
  "kind.tool_result": "Результат инструмента",
  "kind.human": "Человек",
  "kind.error": "Ошибка",
  "kind.system": "Система",
  "value.title": "Ценность",
  "value.sub": "Измерено на этом проекте. Ничего не оценено «на глаз».",
  "value.notMeasured": "не измерено",
  "value.acceptance": "Рамки Claude приняты без правок",
  "value.boxes": "рамок Claude",
  "value.corrected": "исправлено",
  "value.rejected": "отклонено",
  "value.added": "добавлено вами",
  "value.costFrame": "Стоимость Claude на кадр",
  "value.labelingCost": "вся разметка",
  "value.claudeLatency": "Claude на кадр",
  "value.localLatency": "Локальная модель на кадр",
  "value.fps": "FPS",
  "value.manual": "Ручная разметка на кадр",
  "value.review": "Проверка на кадр",
  "value.trialFrames": "кадров в замере",
  "findings.auditor": "Аудитор",
  "findings.apply": "Применить",
  "findings.dismiss": "Отклонить",
  "findings.open": "открытых находок аудитора",
  "findings.filter": "Находки аудитора",
  "findings.boxLabel": "аудитор",
  "findings.flag": "пометка",
  "findings.boxFix": "исправление рамки",
};

const DICT: Record<Lang, Record<MsgKey, string>> = { en, ru };
const STORAGE_KEY = "cognitix.lang";

function initial(): Lang {
  try {
    return window.localStorage.getItem(STORAGE_KEY) === "ru" ? "ru" : "en";
  } catch {
    return "en";
  }
}

let current: Lang = initial();
const listeners = new Set<() => void>();

export function setLang(lang: Lang): void {
  current = lang;
  try {
    window.localStorage.setItem(STORAGE_KEY, lang);
  } catch {
    /* storage unavailable (private mode): keep the choice for this session only */
  }
  document.documentElement.lang = lang;
  listeners.forEach((l) => l());
}

function subscribe(l: () => void): () => void {
  listeners.add(l);
  return () => listeners.delete(l);
}

export function useLang(): Lang {
  return useSyncExternalStore(subscribe, () => current);
}

export function useT(): (key: MsgKey) => string {
  const lang = useLang();
  return (key) => DICT[lang][key];
}

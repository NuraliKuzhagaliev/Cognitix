import type { Lang } from "../i18n";
import type { Stage } from "../types";

export const STAGE_ORDER: Stage[] = ["describe", "discover", "validate", "train", "deploy", "improve"];

export const STAGE_LABEL: Record<Stage, string> = {
  describe: "Describe",
  discover: "Discover",
  validate: "Validate",
  train: "Train",
  deploy: "Deploy",
  improve: "Improve",
};

export const STAGE_HINT: Record<Lang, Record<Stage, string>> = {
  en: {
    describe: "Task and specification",
    discover: "Keyframes and Claude proposals",
    validate: "Review labels",
    train: "Train the model",
    deploy: "Edge package",
    improve: "Events and corrections",
  },
  ru: {
    describe: "Задача и спецификация",
    discover: "Ключевые кадры и предложения Claude",
    validate: "Проверка разметки",
    train: "Обучение модели",
    deploy: "Пакет для устройства",
    improve: "События и исправления",
  },
};

export const ROLE_LABEL: Record<Lang, Record<string, string>> = {
  en: {
    planner: "Planner (specification)",
    labeler: "VLM labeler (frames)",
    engineer: "ML engineer (training)",
    copilot: "Copilot (questions)",
  },
  ru: {
    planner: "Планировщик (спецификация)",
    labeler: "VLM-разметчик (кадры)",
    engineer: "ML-инженер (обучение)",
    copilot: "Copilot (вопросы)",
  },
};

export function roleLabel(role: string, lang: Lang): string {
  return ROLE_LABEL[lang][role] ?? role;
}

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

export const STAGE_HINT: Record<Stage, string> = {
  describe: "Задача и спецификация",
  discover: "Ключевые кадры и предложения Claude",
  validate: "Проверка разметки",
  train: "Обучение модели",
  deploy: "Пакет для устройства",
  improve: "События и исправления",
};

export const ROLE_LABEL: Record<string, string> = {
  planner: "Планировщик (спецификация)",
  labeler: "VLM-разметчик (кадры)",
  engineer: "ML-инженер (обучение)",
  copilot: "Copilot (вопросы)",
};

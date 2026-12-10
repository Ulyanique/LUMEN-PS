export const PSTAGES = [
  'Загрузка',
  'Выравнивание',
  'Калибровка',
  'Солвер',
  'Шероховатость',
  'Высота FFT',
  'Экспорт',
] as const;

const STAGE_MAP: Record<string, number> = {
  '[objects]': 0,
  '[crop]': 0,
  '[load]': 0,
  '[rigid]': 1,
  '[nonrigid]': 1,
  '[valid]': 1,
  '[calib]': 2,
  '[solve]': 3,
  '[misreg]': 3,
  '[roughness]': 4,
  '[integrate]': 5,
  '[out]': 6,
  '[qa]': 6,
  '[atlas]': 6,
  '[done]': 7,
};

export interface ProgressState {
  stage: number;
  multi: boolean;
  object: number;
  count: number;
}

export function advanceProgress(current: ProgressState, line: string): ProgressState {
  const progress = { ...current };
  if (line.includes('[objects]')) progress.multi = true;
  const objectMatch = line.match(/\[objects\]\s+reconstructing object\s+(\d+)\/(\d+)/i);
  if (objectMatch) {
    progress.object = Number(objectMatch[1]);
    progress.count = Number(objectMatch[2]);
    progress.stage = 0;
    return progress;
  }
  for (const [prefix, index] of Object.entries(STAGE_MAP)) {
    if (!line.includes(prefix)) continue;
    const exact = progress.multi && (/^\[object\s+\d+\]/i.test(line) || prefix === '[atlas]');
    progress.stage = exact ? index : Math.max(progress.stage, index);
  }
  return progress;
}

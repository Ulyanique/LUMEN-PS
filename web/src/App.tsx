import { zipSync } from 'fflate';
import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { fetchKiwiSampleScans, generateSyntheticReliefScans } from './pipeline/demoSamples';
import type { PipelineInputs } from './pipeline/runner';
import {
  OPTIONAL_ROLES,
  PRIMARY_ROLES,
  type BaselineStatistic,
  type LightSideMode,
  type OutputFileEntry,
  type PipelineConfig,
  type RejectionMode,
  type RoughnessMethod,
  type ScanRole,
} from './pipeline/types';
import {
  createSession,
  deleteSession,
  getScanFile,
  getSession,
  getSessionResults,
  isReadyToRun,
  listSessions,
  putScanFile,
  removeScanFile,
  renameSession,
  resetAllScans,
  saveSessionResults,
  updateSessionMeta,
  type SessionMeta,
} from './storage/sessions';
import { advanceProgress, PSTAGES, type ProgressState } from './viewer/progress';
import { RelightRenderer } from './viewer/relight';
import type { WorkerRequest, WorkerResponse } from './worker/pipelineWorker';

type StageName = 'capture' | 'process' | 'results';

const RESULT_META: Record<string, [string, string]> = {
  'normal_gl.png': ['Нормали OpenGL', 'Карты материала'],
  'normal_dx.png': ['Нормали DirectX', 'Карты материала'],
  'albedo_srgb.png': ['Альбедо (sRGB)', 'Карты материала'],
  'albedo.png': ['Альбедо (линейное 16 бит)', 'Карты материала'],
  'alpha.png': ['Альфа-маска', 'Карты материала'],
  'height.png': ['Карта высот (16 бит)', 'Карты материала'],
  'roughness.png': ['Шероховатость (выбранная)', 'Карты материала'],
  'roughness_consensus.png': ['Шероховатость — консенсус', 'Карты материала'],
  'roughness_ggx.png': ['Шероховатость — GGX', 'Карты материала'],
  'roughness_beckmann.png': ['Шероховатость — Beckmann', 'Карты материала'],
  'roughness_ward.png': ['Шероховатость — Ward', 'Карты материала'],
  'albedo_srgb_rgba.png': ['Альбедо RGBA', 'Карты материала'],
  'normal_gl_rgba.png': ['Нормали RGBA', 'Карты материала'],
  'qa/normal_preview.png': ['Предпросмотр нормалей', 'Диагностика'],
  'qa/subsurface_hint.png': ['Подповерхностное рассеяние (R−B)', 'Диагностика'],
  'qa/mask_agreement.png': ['Согласованность масок', 'Диагностика'],
  'qa/rejection_coverage.png': ['Покрытие сэмплов (отсев бликов)', 'Диагностика'],
  'qa/misreg_repair.png': ['Карта коррекции совмещения', 'Диагностика'],
  'qa/roughness_detail_preview.png': ['Детализация шероховатости', 'Диагностика'],
  'qa/roughness_model_agreement.png': ['Согласие моделей шероховатости', 'Диагностика'],
  'qa/object_detection.png': ['Найденные объекты', 'Диагностика'],
};

function resultLabel(name: string): [string, string] {
  if (RESULT_META[name]) return RESULT_META[name];
  const match = name.match(/^qa\/(observed|predicted|residual)_scan(\d)\.png$/);
  if (match) {
    const kindMap: Record<string, string> = {
      observed: 'Наблюдение',
      predicted: 'Модель (перерендер)',
      residual: 'Невязка',
    };
    return [`${kindMap[match[1]] ?? match[1]} — скан ${match[2]}`, 'Диагностика'];
  }
  const plain = name
    .split('/')
    .at(-1)!
    .replace(/\.png$/i, '')
    .replace(/_/g, ' ');
  return [plain, name.startsWith('qa/') ? 'Диагностика' : 'Карты материала'];
}

function formatStatusTag(status: SessionMeta['status']): string {
  if (status === 'done') return 'готово';
  if (status === 'ready') return 'к расчёту';
  return 'пусто';
}

function formatSourceLabel(src: string): string {
  if (src === 'sample') return 'демо';
  if (src === 'synthetic') return 'синтет.';
  if (src === 'uploaded') return 'файл';
  return src;
}

function formatLightSide(side: 'left' | 'right'): string {
  return side === 'left' ? 'слева' : 'справа';
}

function formatLightMode(mode: LightSideMode): string {
  if (mode === 'auto') return 'авто';
  return mode === 'left' ? 'слева' : 'справа';
}

function formatBytes(n: number): string {
  return n > 1e6 ? `${(n / 1e6).toFixed(1)} МБ` : `${Math.max(1, Math.round(n / 1024))} КБ`;
}

function lightVectors(az0: number, el: number, thetas: number[]) {
  const er = (el * Math.PI) / 180;
  const ch = Math.cos(er);
  const sz = Math.sin(er);
  return thetas.map((theta) => {
    const a = ((az0 - theta) * Math.PI) / 180;
    return {
      x: (ch * Math.cos(a)).toFixed(2),
      y: (ch * Math.sin(a)).toFixed(2),
      z: sz.toFixed(2),
    };
  });
}

function bytesToBlob(bytes: Uint8Array, mime?: string): Blob {
  const ab = new ArrayBuffer(bytes.byteLength);
  new Uint8Array(ab).set(bytes);
  return mime ? new Blob([ab], { type: mime }) : new Blob([ab]);
}

function downloadBlob(bytes: Uint8Array, filename: string, mime = 'application/octet-stream') {
  const blob = bytesToBlob(bytes, mime);
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 4000);
}

export default function App() {
  const [sessions, setSessions] = useState<SessionMeta[]>([]);
  const [currentSession, setCurrentSession] = useState<SessionMeta | null>(null);
  const [stage, setStage] = useState<StageName>('capture');

  // Scan preview Object URLs
  const [scanUrls, setScanUrls] = useState<Partial<Record<ScanRole, string>>>({});
  // Result files & preview Object URLs
  const [resultFiles, setResultFiles] = useState<OutputFileEntry[]>([]);
  const [resultUrls, setResultUrls] = useState<Record<string, string>>({});

  // Worker & job state
  const workerRef = useRef<Worker | null>(null);
  const activeJobIdRef = useRef<string | null>(null);
  const [jobRunning, setJobRunning] = useState(false);
  const [jobError, setJobError] = useState<string | null>(null);
  const [progress, setProgress] = useState<ProgressState>({
    stage: 0,
    multi: false,
    object: 0,
    count: 0,
  });

  // Logs & UI drawers
  const [logs, setLogs] = useState<string[]>([]);
  const [logOpen, setLogOpen] = useState(false);
  const logConsoleRef = useRef<HTMLPreElement | null>(null);

  // Modals
  const [newModalOpen, setNewModalOpen] = useState(false);
  const [newName, setNewName] = useState('');
  const [renameTarget, setRenameTarget] = useState<SessionMeta | null>(null);
  const [renameValue, setRenameValue] = useState('');
  const [deleteTarget, setDeleteTarget] = useState<SessionMeta | null>(null);
  const [resetModalOpen, setResetModalOpen] = useState(false);
  const [demoLoading, setDemoLoading] = useState(false);

  // Drag & Drop state
  const [draggingBatch, setDraggingBatch] = useState(false);
  const [dragOverSlot, setDragOverSlot] = useState<ScanRole | null>(null);
  const batchFileInputRef = useRef<HTMLInputElement | null>(null);

  // Raw JSON override editor
  const [rawJsonText, setRawJsonText] = useState('');
  const [jsonStatus, setJsonStatus] = useState('');

  // Results viewer state
  const [resultMode, setResultMode] = useState<'relight' | 'map'>('relight');
  const [selectedMap, setSelectedMap] = useState<string | null>(null);
  const [mapZoom, setMapZoom] = useState(100);
  const [mapBg, setMapBg] = useState<'checker' | 'dark'>('checker');

  // Relight controls
  const relightCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const relightRef = useRef<RelightRenderer | null>(null);
  const [rlEl, setRlEl] = useState(35);
  const [rlAmb, setRlAmb] = useState(12);
  const [rlSpec, setRlSpec] = useState(100);
  const [rlDx, setRlDx] = useState(false);
  const [rlBg, setRlBg] = useState<1 | 0>(1);
  const [rlOrbit, setRlOrbit] = useState(false);

  const appendLog = useCallback((line: string) => {
    setLogs((prev) => [...prev, line]);
    setProgress((prev) => advanceProgress(prev, line));
  }, []);

  useEffect(() => {
    if (logConsoleRef.current) {
      logConsoleRef.current.scrollTop = logConsoleRef.current.scrollHeight;
    }
  }, [logs, logOpen]);

  const refreshSessions = useCallback(async () => {
    const list = await listSessions();
    setSessions(list);
  }, []);

  useEffect(() => {
    refreshSessions();
  }, [refreshSessions]);

  // Manage scan preview URLs when session changes
  const refreshScanPreviews = useCallback(async (sid: string) => {
    const roles: ScanRole[] = [...PRIMARY_ROLES, ...OPTIONAL_ROLES];
    const nextUrls: Partial<Record<ScanRole, string>> = {};
    for (const r of roles) {
      const f = await getScanFile(sid, r);
      if (f) {
        nextUrls[r] = URL.createObjectURL(bytesToBlob(f.bytes));
      }
    }
    setScanUrls((prev) => {
      Object.values(prev).forEach((u) => u && URL.revokeObjectURL(u));
      return nextUrls;
    });
  }, []);

  // Manage result preview URLs when resultFiles change
  useEffect(() => {
    const urls: Record<string, string> = {};
    for (const f of resultFiles) {
      if (f.kind === 'png') {
        const displayBytes = f.previewData ?? f.data;
        urls[f.name] = URL.createObjectURL(bytesToBlob(displayBytes, 'image/png'));
      }
    }
    setResultUrls((prev) => {
      Object.values(prev).forEach((u) => URL.revokeObjectURL(u));
      return urls;
    });
    return () => {
      Object.values(urls).forEach((u) => URL.revokeObjectURL(u));
    };
  }, [resultFiles]);

  const openSession = useCallback(
    async (sid: string) => {
      const meta = await getSession(sid);
      if (!meta) return;
      setCurrentSession(meta);
      setRawJsonText(JSON.stringify(meta.config, null, 2));
      setLogs([]);
      setJobError(null);
      setSelectedMap(null);
      setResultMode('relight');
      await refreshScanPreviews(sid);
      const savedResults = await getSessionResults(sid);
      setResultFiles(savedResults);

      if (meta.status === 'done' && savedResults.length > 0) {
        setProgress({
          stage: PSTAGES.length,
          multi: meta.config.multi_object.enabled,
          object: 0,
          count: 0,
        });
        setStage('results');
      } else if (isReadyToRun(meta)) {
        setProgress({ stage: 0, multi: meta.config.multi_object.enabled, object: 0, count: 0 });
        setStage('process');
      } else {
        setProgress({ stage: 0, multi: false, object: 0, count: 0 });
        setStage('capture');
      }
    },
    [refreshScanPreviews]
  );

  const returnToBoot = useCallback(async () => {
    setCurrentSession(null);
    setResultFiles([]);
    await refreshSessions();
  }, [refreshSessions]);

  // Create session handler
  const handleCreateSession = async (e: React.FormEvent) => {
    e.preventDefault();
    const meta = await createSession(newName || 'Образец без названия');
    setNewModalOpen(false);
    setNewName('');
    await refreshSessions();
    await openSession(meta.id);
  };

  // Quick-launch built-in Kiwi Leaf demo or Synthetic demo directly from Boot or Capture
  const handleLaunchDemo = async (kind: 'kiwi' | 'synthetic', intoCurrentSession = false) => {
    setDemoLoading(true);
    try {
      let sid = intoCurrentSession && currentSession ? currentSession.id : '';
      if (!sid) {
        const title =
          kind === 'kiwi'
            ? 'Лист киви (демо 1200 dpi)'
            : 'Ботанический барельеф (синтетика)';
        const created = await createSession(title);
        sid = created.id;
      }

      const scans =
        kind === 'kiwi' ? await fetchKiwiSampleScans() : generateSyntheticReliefScans(512);

      for (const role of PRIMARY_ROLES) {
        const entry = scans[role as 'k0' | 'k1' | 'k2' | 'k3'];
        await putScanFile(
          sid,
          role,
          entry.name,
          entry.bytes,
          kind === 'kiwi' ? 'sample' : 'synthetic'
        );
      }

      await updateSessionMeta(sid, (m) => {
        m.config.runtime.scale = kind === 'kiwi' ? 0.5 : 1.0;
        return m;
      });

      await refreshSessions();
      await openSession(sid);
      appendLog(
        `[demo] загружены 4 скана (${
          kind === 'kiwi' ? 'Лист киви 0°/90°/180°/270°' : 'Синтетический ботанический рельеф'
        })`
      );
    } catch (err) {
      appendLog(
        `[error] ошибка загрузки демо: ${err instanceof Error ? err.message : String(err)}`
      );
    } finally {
      setDemoLoading(false);
    }
  };

  // Upload single or multiple scan files
  const handleImportRole = async (role: ScanRole, file: File) => {
    if (!currentSession) return;
    const buf = await file.arrayBuffer();
    const updated = await putScanFile(
      currentSession.id,
      role,
      file.name,
      new Uint8Array(buf),
      'uploaded'
    );
    setCurrentSession(updated);
    await refreshScanPreviews(currentSession.id);
    appendLog(`[import] ${role}: ${file.name} (${formatBytes(buf.byteLength)})`);
  };

  const handleBatchFiles = async (fileList: FileList | File[]) => {
    if (!currentSession) return;
    const files = Array.from(fileList).filter((f) =>
      /\.(png|jpe?g|tiff?|webp|bmp)$/i.test(f.name)
    );
    if (!files.length) return;

    files.sort((a, b) => a.name.localeCompare(b.name, undefined, { numeric: true }));
    const assigned = new Map<ScanRole, File>();
    const unassigned: File[] = [];

    for (const f of files) {
      const stem = f.name.toLowerCase();
      if (stem.includes('flat')) assigned.set('flat', f);
      else if (stem.includes('calib0') || stem.includes('calib_0')) assigned.set('calib0', f);
      else if (stem.includes('calib90') || stem.includes('calib_90')) assigned.set('calib90', f);
      else if (/(^|[^0-9])0([^0-9]|$)|k0/.test(stem) && !assigned.has('k0')) assigned.set('k0', f);
      else if (/(^|[^0-9])(1|90)([^0-9]|$)|k1/.test(stem) && !assigned.has('k1'))
        assigned.set('k1', f);
      else if (/(^|[^0-9])(2|180)([^0-9]|$)|k2/.test(stem) && !assigned.has('k2'))
        assigned.set('k2', f);
      else if (/(^|[^0-9])(3|270)([^0-9]|$)|k3/.test(stem) && !assigned.has('k3'))
        assigned.set('k3', f);
      else unassigned.push(f);
    }

    for (const role of PRIMARY_ROLES) {
      if (!assigned.has(role) && unassigned.length > 0) {
        assigned.set(role, unassigned.shift()!);
      }
    }

    let latest = currentSession;
    for (const [role, file] of assigned.entries()) {
      const buf = await file.arrayBuffer();
      latest = await putScanFile(latest.id, role, file.name, new Uint8Array(buf), 'uploaded');
      appendLog(`[import] ${role} <- ${file.name} (${formatBytes(buf.byteLength)})`);
    }
    setCurrentSession(latest);
    await refreshScanPreviews(latest.id);
  };

  const handleRemoveRole = async (role: ScanRole) => {
    if (!currentSession) return;
    const updated = await removeScanFile(currentSession.id, role);
    setCurrentSession(updated);
    await refreshScanPreviews(currentSession.id);
    appendLog(`[import] слот ${role} очищен`);
  };

  const handleResetScans = async () => {
    if (!currentSession) return;
    const updated = await resetAllScans(currentSession.id);
    setCurrentSession(updated);
    setResetModalOpen(false);
    await refreshScanPreviews(currentSession.id);
    appendLog('[scan] все сканы удалены из сессии');
  };

  // Config updater helper
  const updateConfig = async (mutator: (cfg: PipelineConfig) => void) => {
    if (!currentSession) return;
    const updated = await updateSessionMeta(currentSession.id, (m) => {
      mutator(m.config);
      return m;
    });
    setCurrentSession(updated);
    setRawJsonText(JSON.stringify(updated.config, null, 2));
  };

  // Run pipeline in Web Worker
  const handleRunPipeline = async () => {
    if (!currentSession || jobRunning) return;
    setLogOpen(true);
    setJobError(null);
    setJobRunning(true);
    setProgress({
      stage: 0,
      multi: currentSession.config.multi_object.enabled,
      object: 0,
      count: 0,
    });

    try {
      const [k0, k1, k2, k3, flat, calib0, calib90] = await Promise.all([
        getScanFile(currentSession.id, 'k0'),
        getScanFile(currentSession.id, 'k1'),
        getScanFile(currentSession.id, 'k2'),
        getScanFile(currentSession.id, 'k3'),
        getScanFile(currentSession.id, 'flat'),
        getScanFile(currentSession.id, 'calib0'),
        getScanFile(currentSession.id, 'calib90'),
      ]);

      if (!k0 || !k1 || !k2 || !k3) {
        throw new Error('Необходимы все четыре основных поворота (k0, k1, k2, k3).');
      }

      const inputs: PipelineInputs = {
        k0: { name: k0.name, bytes: k0.bytes.slice() },
        k1: { name: k1.name, bytes: k1.bytes.slice() },
        k2: { name: k2.name, bytes: k2.bytes.slice() },
        k3: { name: k3.name, bytes: k3.bytes.slice() },
        flat: flat ? { name: flat.name, bytes: flat.bytes.slice() } : null,
        calib0: calib0 ? { name: calib0.name, bytes: calib0.bytes.slice() } : null,
        calib90: calib90 ? { name: calib90.name, bytes: calib90.bytes.slice() } : null,
      };

      if (workerRef.current) {
        workerRef.current.terminate();
      }
      const worker = new Worker(new URL('./worker/pipelineWorker.ts', import.meta.url), {
        type: 'module',
      });
      workerRef.current = worker;

      const jobId = `job-${Date.now()}`;
      activeJobIdRef.current = jobId;
      const sid = currentSession.id;

      appendLog(`[run] запуск реконструкции фотометрического стерео в браузере (${sid})...`);

      worker.onmessage = async (ev: MessageEvent<WorkerResponse>) => {
        const msg = ev.data;
        if (msg.jobId !== activeJobIdRef.current) return;

        if (msg.type === 'log') {
          appendLog(msg.line);
        } else if (msg.type === 'done') {
          setJobRunning(false);
          setProgress((p) => ({ ...p, stage: PSTAGES.length }));
          const savedMeta = await saveSessionResults(sid, msg.summary, msg.files);
          setCurrentSession(savedMeta);
          setResultFiles(msg.files);
          appendLog(
            `[done] готово за ${(msg.summary.duration_ms / 1000).toFixed(2)} с — создано карт: ${
              msg.files.length
            }`
          );
          worker.terminate();
          workerRef.current = null;
        } else if (msg.type === 'error') {
          setJobRunning(false);
          if (msg.cancelled) {
            appendLog('[cancel] реконструкция отменена');
          } else {
            setJobError(msg.error);
            appendLog(`[error] ${msg.error}`);
          }
          worker.terminate();
          workerRef.current = null;
        }
      };

      worker.onerror = (err) => {
        setJobRunning(false);
        const msg = err.message || 'Ошибка выполнения Web Worker';
        setJobError(msg);
        appendLog(`[error] ${msg}`);
      };

      const req: WorkerRequest = {
        type: 'run',
        jobId,
        config: currentSession.config,
        inputs,
      };
      worker.postMessage(req);
    } catch (err) {
      setJobRunning(false);
      const msg = err instanceof Error ? err.message : String(err);
      setJobError(msg);
      appendLog(`[error] ${msg}`);
    }
  };

  const handleCancelJob = () => {
    if (workerRef.current && activeJobIdRef.current) {
      workerRef.current.terminate();
      workerRef.current = null;
      activeJobIdRef.current = null;
      setJobRunning(false);
      appendLog('[cancel] поток реконструкции остановлен пользователем');
    }
  };

  // Mount WebGL2 Relight renderer when on Results stage & mode='relight'
  useEffect(() => {
    if (stage !== 'results' || resultMode !== 'relight') {
      if (relightRef.current) {
        relightRef.current.dispose();
        relightRef.current = null;
      }
      return;
    }

    const canvas = relightCanvasRef.current;
    const nUrl = resultUrls['normal_gl.png'];
    const aUrl = resultUrls['albedo_srgb.png'] || resultUrls['albedo.png'];
    const alUrl = resultUrls['alpha.png'] || aUrl;
    const rUrl = resultUrls['roughness.png'] || null;

    if (!canvas || !nUrl || !aUrl || !alUrl) return;

    let renderer: RelightRenderer | null = null;
    try {
      renderer = new RelightRenderer(canvas);
      renderer.setParam('el', rlEl);
      renderer.setParam('ambient', rlAmb / 100);
      renderer.setParam('specular', rlSpec / 100);
      renderer.setParam('dx', rlDx);
      renderer.setParam('backdrop', rlBg);
      renderer.setParam('orbit', rlOrbit);
      renderer.loadUrls(nUrl, aUrl, alUrl, rUrl).catch((e) => {
        appendLog(`[error] ошибка загрузки текстур WebGL: ${e.message}`);
      });
      relightRef.current = renderer;
    } catch (e) {
      appendLog(`[error] WebGL2: ${e instanceof Error ? e.message : String(e)}`);
    }

    return () => {
      if (renderer) renderer.dispose();
      relightRef.current = null;
    };
  }, [stage, resultMode, resultUrls, appendLog]);

  // Sync slider state to active RelightRenderer without recreating GL context
  useEffect(() => {
    const rl = relightRef.current;
    if (!rl) return;
    rl.setParam('el', rlEl);
    rl.setParam('ambient', rlAmb / 100);
    rl.setParam('specular', rlSpec / 100);
    rl.setParam('dx', rlDx);
    rl.setParam('backdrop', rlBg);
    rl.setParam('orbit', rlOrbit);
  }, [rlEl, rlAmb, rlSpec, rlDx, rlBg, rlOrbit]);

  // Download all deliverables & QA as ZIP
  const handleDownloadZip = () => {
    if (!currentSession || !resultFiles.length) return;
    const entries: Record<string, Uint8Array> = {};
    for (const f of resultFiles) {
      entries[f.name] = f.data;
    }
    const zipped = zipSync(entries, { level: 0 });
    const safeSlug = currentSession.name
      .toLowerCase()
      .replace(/[^a-z0-9а-яё]+/gi, '-')
      .replace(/^-|-$/g, '');
    downloadBlob(zipped, `${safeSlug || 'lumen-ps'}-maps.zip`, 'application/zip');
  };

  const ready = currentSession ? isReadyToRun(currentSession) : false;
  const done = currentSession?.status === 'done' && resultFiles.length > 0;

  const progressCompletion = useMemo(() => {
    let comp = progress.stage / PSTAGES.length;
    if (progress.multi && progress.count > 0) {
      comp = (Math.max(0, progress.object - 1) + comp) / progress.count;
    }
    return Math.min(100, Math.max(0, comp * 100));
  }, [progress]);

  const pngFiles = useMemo(() => resultFiles.filter((f) => f.kind === 'png'), [resultFiles]);
  const materialMaps = useMemo(
    () => pngFiles.filter((f) => !f.name.startsWith('qa/')),
    [pngFiles]
  );
  const qaMaps = useMemo(() => pngFiles.filter((f) => f.name.startsWith('qa/')), [pngFiles]);
  const reportFile = useMemo(
    () => resultFiles.find((f) => f.name === 'qa/report.txt') ?? null,
    [resultFiles]
  );

  const selectedFileEntry = useMemo(
    () => resultFiles.find((f) => f.name === selectedMap) ?? null,
    [resultFiles, selectedMap]
  );

  return (
    <>
      {/* ВЕРХНЯЯ ПАНЕЛЬ */}
      <header className="topbar">
        <div className="brand">
          <img
            className="brand-logo"
            src="./brand/lumen-ps-horizontal-dark.svg"
            alt="LUMEN-PS"
            width={920}
            height={256}
            onClick={returnToBoot}
            title="Вернуться к списку сессий"
          />
          <span className="model">МОДЕЛЬ&nbsp;PS&#8209;4 · ВЕБ&#8209;ВЕРСИЯ (100% В БРАУЗЕРЕ)</span>
        </div>
        <div className="topbar-actions">
          <div
            className={`pill ${jobRunning ? 'pill--busy' : 'pill--ok'}`}
            title="Статус браузерного вычислительного ядра"
          >
            <span className="led" />
            <span className="pill-text">
              {jobRunning ? 'идёт реконструкция…' : 'WebGL2 + Worker готовы'}
            </span>
          </div>
        </div>
      </header>

      {/* СТАРТОВЫЙ ЭКРАН / БИБЛИОТЕКА СЕССИЙ */}
      {!currentSession && (
        <section className="boot">
          <div className="boot-core">
            <div className="boot-sweep" aria-hidden="true" />
            <img
              className="boot-logo"
              src="./brand/lumen-ps-symbol-dark.svg"
              alt=""
              width={256}
              height={256}
            />
            <h1 className="boot-title">
              <img
                src="./brand/lumen-ps-wordmark-dark.svg"
                alt="LUMEN-PS"
                width={566}
                height={112}
              />
            </h1>
            <p className="boot-sub">
              Превратите четыре скана планшетного сканера (0°, 90°, 180°, 270°) в 16-битные карты
              нормалей, альбедо, шероховатости, высот и альфа-маски — прямо в браузере, без отправки
              файлов на сервер.
            </p>

            <div className="boot-device">
              <span className="led" style={{ background: 'var(--ok)', color: 'var(--ok)' }} />
              <span>
                локальный движок · <b>Web Worker + FFT + WebGL2 PBR</b> · хранилище IndexedDB
              </span>
            </div>

            <div className="boot-actions">
              <button
                className="btn btn--primary"
                onClick={() => {
                  setNewName('');
                  setNewModalOpen(true);
                }}
              >
                Новая сессия
              </button>
              <button
                className="btn"
                disabled={demoLoading}
                onClick={() => handleLaunchDemo('kiwi', false)}
              >
                {demoLoading ? 'Загрузка демо…' : 'Демо: лист киви'}
              </button>
              <button
                className="btn btn--ghost"
                disabled={demoLoading}
                onClick={() => handleLaunchDemo('synthetic', false)}
              >
                Демо: барельеф
              </button>
            </div>

            <div className="boot-recent">
              <div className="eyebrow">Сессии в браузере (IndexedDB)</div>
              <ul className="recent-list">
                {sessions.length === 0 ? (
                  <li className="muted" style={{ padding: '6px 0', fontSize: 12 }}>
                    пока пусто — создайте новую сессию или нажмите «Демо: лист киви»
                  </li>
                ) : (
                  sessions.map((m) => (
                    <li key={m.id} className="recent-item" onClick={() => openSession(m.id)}>
                      <span className="r-name">{m.name}</span>
                      <span className="r-meta">
                        {m.created.slice(0, 16).replace('T', ' ')}
                        <span
                          className={`tag ${
                            m.status === 'done'
                              ? 'tag--done'
                              : m.status === 'ready'
                              ? 'tag--ready'
                              : ''
                          }`}
                        >
                          {formatStatusTag(m.status)}
                        </span>
                      </span>
                      <span className="recent-actions" onClick={(e) => e.stopPropagation()}>
                        <button
                          type="button"
                          className="recent-action recent-rename"
                          onClick={() => {
                            setRenameTarget(m);
                            setRenameValue(m.name);
                          }}
                        >
                          Переименовать
                        </button>
                        <button
                          type="button"
                          className="recent-action recent-delete"
                          onClick={() => setDeleteTarget(m)}
                        >
                          Удалить
                        </button>
                      </span>
                    </li>
                  ))
                )}
              </ul>
            </div>
          </div>
        </section>
      )}

      {/* РАБОЧАЯ ОБЛАСТЬ */}
      {currentSession && (
        <div className="shell">
          <nav className="stages" aria-label="Этапы работы">
            <button
              className="stage"
              onClick={returnToBoot}
              title="Вернуться к списку сессий"
            >
              <span className="stage-n">&larr;</span>
              <span className="stage-l">Сессии</span>
            </button>
            <button
              className={`stage ${stage === 'capture' ? 'active' : ''} ${ready ? 'done' : ''}`}
              onClick={() => setStage('capture')}
            >
              <span className="stage-n">1</span>
              <span className="stage-l">Сканы</span>
            </button>
            <button
              className={`stage ${stage === 'process' ? 'active' : ''} ${done ? 'done' : ''}`}
              disabled={!ready}
              onClick={() => setStage('process')}
            >
              <span className="stage-n">2</span>
              <span className="stage-l">Расчёт</span>
            </button>
            <button
              className={`stage ${stage === 'results' ? 'active' : ''} ${done ? 'done' : ''}`}
              disabled={!done}
              onClick={() => setStage('results')}
            >
              <span className="stage-n">3</span>
              <span className="stage-l">Результат</span>
            </button>
          </nav>

          <main className="stage-main">
            {/* ЭТАП 1: ЗАГРУЗКА СКАНОВ */}
            {stage === 'capture' && (
              <div>
                <div className="stage-heading">
                  <div>
                    <div className="eyebrow">Этап 1 / Импорт исходников</div>
                    <h2 className="stage-title">Загрузите четыре поворота</h2>
                    <p className="stage-lead">
                      Добавьте четыре скана под углами 0°, 90°, 180° и 270° по часовой стрелке (PNG
                      8/16 бит, TIFF 8/16 бит, WebP или JPEG) либо загрузите встроенный демо-набор.
                    </p>
                  </div>
                  <div className="demo-bar">
                    <button
                      type="button"
                      className="btn btn--sm"
                      disabled={demoLoading || jobRunning}
                      onClick={() => handleLaunchDemo('kiwi', true)}
                    >
                      Загрузить демо (лист киви)
                    </button>
                    <button
                      type="button"
                      className="btn btn--sm btn--ghost"
                      disabled={demoLoading || jobRunning}
                      onClick={() => handleLaunchDemo('synthetic', true)}
                    >
                      Синтетический барельеф
                    </button>
                  </div>
                </div>

                <div
                  className={`dropzone-banner ${draggingBatch ? 'dragging' : ''}`}
                  onDragOver={(e) => {
                    e.preventDefault();
                    setDraggingBatch(true);
                  }}
                  onDragLeave={() => setDraggingBatch(false)}
                  onDrop={(e) => {
                    e.preventDefault();
                    setDraggingBatch(false);
                    if (e.dataTransfer.files?.length) {
                      handleBatchFiles(e.dataTransfer.files);
                    }
                  }}
                >
                  <div>
                    <b style={{ color: 'var(--amber)' }}>Пакетное перетаскивание:</b> перетащите все
                    4 файла сюда одновременно (<span className="mono">k0..k3</span> распределятся
                    автоматически по имени или порядку). Сканируйте одну и ту же сторону образца,
                    поворачивая его на{' '}
                    <span className="mono" style={{ color: 'var(--amber)' }}>
                      90° по часовой стрелке
                    </span>
                    .
                  </div>
                  <div>
                    <button
                      type="button"
                      className="btn btn--sm"
                      onClick={() => batchFileInputRef.current?.click()}
                    >
                      Выбрать 4 файла…
                    </button>
                    <input
                      ref={batchFileInputRef}
                      hidden
                      type="file"
                      multiple
                      accept=".png,.tif,.tiff,.bmp,.jpg,.jpeg,.webp,image/*"
                      onChange={(e) => {
                        if (e.target.files?.length) handleBatchFiles(e.target.files);
                        e.target.value = '';
                      }}
                    />
                  </div>
                </div>

                <div className="scan-grid">
                  {PRIMARY_ROLES.map((role, idx) => {
                    const info = currentSession.scans[role];
                    const url = scanUrls[role];
                    const deg = idx * 90;
                    return (
                      <ScanSlotCard
                        key={role}
                        role={role}
                        label={`${role} · ${deg}°`}
                        info={info}
                        previewUrl={url}
                        dragOver={dragOverSlot === role}
                        onDragState={(over) => setDragOverSlot(over ? role : null)}
                        onSelectFile={(f) => handleImportRole(role, f)}
                        onRemove={() => handleRemoveRole(role)}
                      />
                    );
                  })}
                </div>

                <details className="expander">
                  <summary>
                    Дополнительные эталонные сканы (ровное поле и гофрокартон)
                  </summary>
                  <p className="stage-lead" style={{ marginTop: 4, marginBottom: 10 }}>
                    Необязательный скан чистого фона (<span className="mono">flat</span>) и пара
                    сканов гофрокартона 0°/90° для прямой калибровки угла наклона лампы. Без них
                    LUMEN-PS выравнивает освещённость по белому фону и выполняет самокалибровку
                    автоматически.
                  </p>
                  <div className="scan-grid scan-grid--optional">
                    {OPTIONAL_ROLES.map((role) => {
                      const label =
                        role === 'flat'
                          ? 'ровное поле (flat)'
                          : role === 'calib0'
                          ? 'калибр. 0°'
                          : 'калибр. 90°';
                      return (
                        <ScanSlotCard
                          key={role}
                          role={role}
                          label={label}
                          info={currentSession.scans[role]}
                          previewUrl={scanUrls[role]}
                          dragOver={dragOverSlot === role}
                          onDragState={(over) => setDragOverSlot(over ? role : null)}
                          onSelectFile={(f) => handleImportRole(role, f)}
                          onRemove={() => handleRemoveRole(role)}
                        />
                      );
                    })}
                  </div>
                </details>

                <div className="stage-foot">
                  <div>
                    <button
                      type="button"
                      className="btn btn--danger btn--sm"
                      disabled={Object.keys(currentSession.scans).length === 0 || jobRunning}
                      onClick={() => setResetModalOpen(true)}
                    >
                      Очистить все сканы
                    </button>
                  </div>
                  <div className="foot-actions">
                    <button
                      type="button"
                      className="btn btn--primary"
                      disabled={!ready}
                      onClick={() => setStage('process')}
                    >
                      Перейти к расчёту &rarr;
                    </button>
                  </div>
                </div>
              </div>
            )}

            {/* ЭТАП 2: РАСЧЁТ / НАСТРОЙКИ */}
            {stage === 'process' && (
              <div>
                <div className="stage-heading">
                  <div>
                    <div className="eyebrow">Этап 2 / Реконструкция</div>
                    <h2 className="stage-title">Параметры и расчёт</h2>
                    <p className="stage-lead">
                      Настройте совмещение кадров, подавление бликов, расчёт BRDF-шероховатости и
                      FFT-интегрирование высот. Все вычисления выполняются локально в фоновом потоке
                      Web Worker.
                    </p>
                  </div>
                  <div
                    className={`process-state ${
                      jobRunning ? 'is-running' : done ? 'is-done' : ''
                    }`}
                  >
                    <span className="led" />
                    <div>
                      <b>
                        {jobRunning
                          ? 'Идёт реконструкция'
                          : done
                          ? 'Карты рассчитаны'
                          : 'Готово к запуску'}
                      </b>
                      <small>
                        {jobRunning
                          ? `Этап: ${PSTAGES[Math.min(progress.stage, PSTAGES.length - 1)]}…`
                          : done
                          ? 'Можно пересчитать с новыми параметрами.'
                          : 'Все четыре скана загружены.'}
                      </small>
                    </div>
                  </div>
                </div>

                <div className="process-layout">
                  <section className="settings-stack">
                    {/* 01 Набор объектов */}
                    <div className="settings-section">
                      <div className="settings-title">
                        <span>01</span>
                        <div>
                          <b>Набор объектов</b>
                          <small>Один образец или независимая сборка нескольких объектов в атлас.</small>
                        </div>
                      </div>
                      <ToggleField
                        label="Несколько отдельных объектов"
                        note="Находить, сопоставлять и выравнивать разделённые образцы с упаковкой в единый UV-атлас."
                        checked={currentSession.config.multi_object.enabled}
                        disabled={jobRunning}
                        onChange={(v) => updateConfig((c) => (c.multi_object.enabled = v))}
                      />
                      <SelectField
                        label="Размер квадратного атласа"
                        note="Итоговое разрешение при включённом режиме нескольких объектов."
                        value={String(currentSession.config.multi_object.atlas_size)}
                        disabled={jobRunning}
                        options={[
                          ['2048', '2048 × 2048'],
                          ['4096', '4096 × 4096'],
                        ]}
                        onChange={(v) =>
                          updateConfig(
                            (c) => (c.multi_object.atlas_size = Number(v) as 2048 | 4096)
                          )
                        }
                      />
                    </div>

                    {/* 02 Фотометрия и совмещение */}
                    <div className="settings-section">
                      <div className="settings-title">
                        <span>02</span>
                        <div>
                          <b>Фотометрия и выравнивание</b>
                          <small>Как совмещённые сканы преобразуются в поле нормалей.</small>
                        </div>
                      </div>
                      <SelectField
                        label="Сторона лампы сканера"
                        note="«Авто» снимает неоднозначность 180° по теням на стекле и статистике рельефа."
                        value={currentSession.config.light.side}
                        disabled={jobRunning}
                        options={[
                          ['auto', 'Авто (рекомендуется)'],
                          ['left', 'Лампа слева (90°)'],
                          ['right', 'Лампа справа (270°)'],
                        ]}
                        onChange={(v) =>
                          updateConfig((c) => (c.light.side = v as LightSideMode))
                        }
                      />
                      <SelectField
                        label="Отсев выбросов (блики / тени)"
                        note="Исключать зеркальные блики на прожилках и глубокие тени в каждом пикселе."
                        value={currentSession.config.solve.rejection}
                        disabled={jobRunning}
                        options={[
                          ['none', 'Без отсева (все 4 кадра)'],
                          ['drop_brightest', 'Отбросить самый яркий (рекомендуется)'],
                          ['drop_brightest_and_darkest', 'Отбросить самый яркий и тёмный'],
                        ]}
                        onChange={(v) =>
                          updateConfig((c) => (c.solve.rejection = v as RejectionMode))
                        }
                      />
                      <ToggleField
                        label="Эластичное довыравнивание (Optical Flow)"
                        note="Нежёсткая деформация по инвариантному прокси (карта расстояний + прожилки)."
                        checked={currentSession.config.align.nonrigid.enabled}
                        disabled={jobRunning}
                        onChange={(v) => updateConfig((c) => (c.align.nonrigid.enabled = v))}
                      />
                      <ToggleField
                        label="Точечный ремонт несовпадений"
                        note="Пересчёт по 3 сканам (leave-one-out) и локальный гармонический инпейнтинг."
                        checked={currentSession.config.solve.misreg.enabled}
                        disabled={jobRunning}
                        onChange={(v) => updateConfig((c) => (c.solve.misreg.enabled = v))}
                      />
                      <ToggleField
                        label="Искать сквозные отверстия внутри объекта"
                        note="Включайте для перфорированных деталей/плат. Выкл. защищает светлые внутренние участки."
                        checked={currentSession.config.align.mask.detect_interior_holes}
                        disabled={jobRunning}
                        onChange={(v) =>
                          updateConfig((c) => (c.align.mask.detect_interior_holes = v))
                        }
                      />
                    </div>

                    {/* 03 Карты материала и PBR-шероховатость */}
                    <div className="settings-section">
                      <div className="settings-title">
                        <span>03</span>
                        <div>
                          <b>Карты материала и PBR-шероховатость</b>
                          <small>Микрофасетные модели блеска, FFT-высота и обработка краёв.</small>
                        </div>
                      </div>
                      <ToggleField
                        label="Карта шероховатости (Roughness)"
                        note="Оценка блеска GGX / Beckmann / Ward без искусственного растяжения гистограммы."
                        checked={currentSession.config.roughness.enabled}
                        disabled={jobRunning}
                        onChange={(v) => updateConfig((c) => (c.roughness.enabled = v))}
                      />
                      <SelectField
                        label="Модель шероховатости"
                        note="Сравнить все 3 модели (консенсус) или выбрать одну аналитическую BRDF."
                        value={currentSession.config.roughness.method}
                        disabled={jobRunning}
                        options={[
                          ['compare', 'Все три модели (консенсус)'],
                          ['ggx', 'GGX / Trowbridge–Reitz'],
                          ['beckmann', 'Beckmann'],
                          ['ward', 'Ward'],
                        ]}
                        onChange={(v) =>
                          updateConfig((c) => (c.roughness.method = v as RoughnessMethod))
                        }
                      />
                      <NumberField
                        label="Базовая шероховатость"
                        note="Опорное PBR-значение поверхности (например, 0.70 для матового листа)."
                        value={currentSession.config.roughness.baseline}
                        step={0.02}
                        min={0.02}
                        max={1.0}
                        disabled={jobRunning}
                        onChange={(v) => updateConfig((c) => (c.roughness.baseline = v))}
                      />
                      <SelectField
                        label="Целевая статистика базы"
                        note="Какая характеристика распределения привязывается к базовому уровню."
                        value={currentSession.config.roughness.baseline_statistic}
                        disabled={jobRunning}
                        options={[
                          ['median', 'Медиана (доминирующий уровень)'],
                          ['mode', 'Мода гистограммы'],
                          ['mean', 'Среднее значение'],
                        ]}
                        onChange={(v) =>
                          updateConfig(
                            (c) => (c.roughness.baseline_statistic = v as BaselineStatistic)
                          )
                        }
                      />
                      <NumberField
                        label="Сила микродеталей шероховатости"
                        note="Масштаб локальных отклонений от базы (0.25 — аккуратно, 1.0 — полный контраст)."
                        value={currentSession.config.roughness.detail_strength}
                        step={0.05}
                        min={0}
                        max={2}
                        disabled={jobRunning}
                        onChange={(v) => updateConfig((c) => (c.roughness.detail_strength = v))}
                      />
                      <NumberField
                        label="Макс. отклонение от базы"
                        note="Физическое ограничение разброса вокруг базовой шероховатости."
                        value={currentSession.config.roughness.max_deviation}
                        step={0.01}
                        min={0.01}
                        max={0.5}
                        disabled={jobRunning}
                        onChange={(v) => updateConfig((c) => (c.roughness.max_deviation = v))}
                      />
                      <ToggleField
                        label="Карта высот (Frankot–Chellappa FFT)"
                        note="Интегрировать наклоны нормалей в 16-битную карту рельефа."
                        checked={currentSession.config.integrate.enabled}
                        disabled={jobRunning}
                        onChange={(v) => updateConfig((c) => (c.integrate.enabled = v))}
                      />
                      <ToggleField
                        label="Альфа-маска и RGBA-вырезки"
                        note="Сохранять силуэт объекта и готовые текстуры с прозрачным фоном."
                        checked={currentSession.config.output.alpha.enabled}
                        disabled={jobRunning}
                        onChange={(v) => updateConfig((c) => (c.output.alpha.enabled = v))}
                      />
                      <NumberField
                        label="Подрезка кромки (пикс.)"
                        note="Эрозия внешнего контура для удаления засветки от стекла сканера."
                        value={currentSession.config.output.edge.trim_px}
                        step={1}
                        min={0}
                        max={32}
                        disabled={jobRunning}
                        onChange={(v) => updateConfig((c) => (c.output.edge.trim_px = v))}
                      />
                      <NumberField
                        label="Расширение UV-полей (пикс.)"
                        note="Заливка ближайшим валидным пикселем за пределами альфа-контура."
                        value={currentSession.config.output.edge.pad_px}
                        step={1}
                        min={0}
                        max={64}
                        disabled={jobRunning}
                        onChange={(v) => updateConfig((c) => (c.output.edge.pad_px = v))}
                      />
                    </div>

                    {/* 04 Производительность */}
                    <div className="settings-section">
                      <div className="settings-title">
                        <span>04</span>
                        <div>
                          <b>Производительность в браузере</b>
                          <small>Масштаб рабочего разрешения и автокадрирование.</small>
                        </div>
                      </div>
                      <ToggleField
                        label="Автообрезка пустых полей (ROI)"
                        note="Отсекать лишнее белое поле сканера перед точным совмещением и FFT."
                        checked={currentSession.config.runtime.auto_crop}
                        disabled={jobRunning}
                        onChange={(v) => updateConfig((c) => (c.runtime.auto_crop = v))}
                      />
                      <SelectField
                        label="Масштаб рабочего разрешения"
                        note="0.5× — быстро и чётко для работы в браузере; 1.0× — полное исходное разрешение."
                        value={String(currentSession.config.runtime.scale)}
                        disabled={jobRunning}
                        options={[
                          ['0.25', '0.25× (Черновик — мгновенно)'],
                          ['0.5', '0.50× (Оптимально — рекомендуется)'],
                          ['0.75', '0.75× (Высокая детализация)'],
                          ['1', '1.00× (Полное нативное разрешение)'],
                        ]}
                        onChange={(v) => updateConfig((c) => (c.runtime.scale = Number(v)))}
                      />
                    </div>

                    <details className="expander">
                      <summary>Расширенная конфигурация JSON</summary>
                      <textarea
                        value={rawJsonText}
                        onChange={(e) => setRawJsonText(e.target.value)}
                        disabled={jobRunning}
                      />
                      <div style={{ display: 'flex', alignItems: 'center', gap: 10, marginTop: 8 }}>
                        <button
                          type="button"
                          className="btn btn--sm"
                          disabled={jobRunning}
                          onClick={async () => {
                            try {
                              const parsed = JSON.parse(rawJsonText) as PipelineConfig;
                              const updated = await updateSessionMeta(currentSession.id, (m) => ({
                                ...m,
                                config: parsed,
                              }));
                              setCurrentSession(updated);
                              setJsonStatus('Конфигурация применена');
                            } catch (err) {
                              setJsonStatus(
                                `Ошибка JSON: ${err instanceof Error ? err.message : String(err)}`
                              );
                            }
                          }}
                        >
                          Применить JSON
                        </button>
                        <span className="mono muted" style={{ fontSize: 11 }}>
                          {jsonStatus}
                        </span>
                      </div>
                    </details>
                  </section>

                  {/* ПРАВАЯ КОЛОНКА: ПРОГРЕСС И СВОДКА */}
                  <section className="process-console">
                    <div className="prog">
                      <div className="prog-context">
                        {progress.multi
                          ? progress.count > 0
                            ? `Мульти-объектный атлас · Объект ${progress.object} из ${progress.count}`
                            : 'Поиск и сопоставление отдельных объектов'
                          : 'Пайплайн фотометрического стерео (одиночный объект)'}
                      </div>
                      <div className="prog-bar">
                        <div
                          className="prog-fill"
                          style={{ width: `${done && !jobRunning ? 100 : progressCompletion}%` }}
                        />
                      </div>
                      <div className="prog-stages">
                        {PSTAGES.map((label, idx) => {
                          const cur = done && !jobRunning ? PSTAGES.length : progress.stage;
                          const isDone = idx < cur;
                          const isOn = idx === cur && jobRunning;
                          return (
                            <span
                              key={label}
                              className={`pstage ${isDone ? 'done' : ''} ${isOn ? 'on' : ''}`}
                            >
                              {label}
                            </span>
                          );
                        })}
                      </div>
                    </div>

                    {jobError && (
                      <div className="err-box">
                        Ошибка реконструкции:{'\n'}
                        {jobError}
                      </div>
                    )}

                    {currentSession.summary && !jobRunning && (
                      <div>
                        {currentSession.summary.object_count ? (
                          <div className="mono muted" style={{ marginBottom: 8, fontSize: 12 }}>
                            Независимо выровнено объектов: {currentSession.summary.object_count} ·
                            атлас {currentSession.summary.atlas_size} ×{' '}
                            {currentSession.summary.atlas_size}
                          </div>
                        ) : (
                          <div className="mono muted" style={{ marginBottom: 8, fontSize: 12 }}>
                            Итоговый кадр: {currentSession.summary.width} ×{' '}
                            {currentSession.summary.height} пикс. · расчёт за{' '}
                            {(currentSession.summary.duration_ms / 1000).toFixed(2)} с
                          </div>
                        )}
                        <div className="summary-grid">
                          <div className="stat">
                            <div className="n">
                              {formatLightSide(currentSession.summary.light_side)}
                            </div>
                            <div className="l">
                              сторона лампы
                              {currentSession.summary.light_side_mode === 'auto'
                                ? ` · ${Math.round(
                                    currentSession.summary.light_side_confidence * 100
                                  )}%`
                                : ''}
                            </div>
                          </div>
                          <div className="stat">
                            <div className="n">{currentSession.summary.az0.toFixed(0)}°</div>
                            <div className="l">азимут</div>
                          </div>
                          <div className="stat">
                            <div className="n">{currentSession.summary.el.toFixed(0)}°</div>
                            <div className="l">угол места</div>
                          </div>
                          <div className="stat">
                            <div className="n">
                              {Math.max(...currentSession.summary.residual_means).toFixed(3)}
                            </div>
                            <div className="l">макс. невязка</div>
                          </div>
                          <div className="stat">
                            <div className="n">
                              {currentSession.summary.valid_px >= 1e6
                                ? `${(currentSession.summary.valid_px / 1e6).toFixed(2)}M`
                                : `${(currentSession.summary.valid_px / 1e3).toFixed(0)}K`}
                            </div>
                            <div className="l">решено пикс.</div>
                          </div>
                        </div>
                        {currentSession.summary.light_side_warning && (
                          <div className="warn-box">
                            <b>Проверьте сторону лампы сканера</b>
                            {currentSession.summary.light_side_warning}
                          </div>
                        )}
                        {done && (
                          <div
                            style={{ display: 'flex', gap: 10, marginTop: 14, flexWrap: 'wrap' }}
                          >
                            <button
                              type="button"
                              className="btn btn--primary"
                              onClick={() => setStage('results')}
                            >
                              Перейти к просмотру и освещению &rarr;
                            </button>
                            <button type="button" className="btn" onClick={handleDownloadZip}>
                              Скачать всё (.zip)
                            </button>
                          </div>
                        )}
                      </div>
                    )}
                  </section>
                </div>

                <div className="stage-foot">
                  <button
                    type="button"
                    className="btn btn--ghost"
                    onClick={() => setStage('capture')}
                  >
                    &larr; К сканам
                  </button>
                  <div className="foot-actions">
                    {jobRunning && (
                      <button
                        type="button"
                        className="btn btn--danger"
                        onClick={handleCancelJob}
                      >
                        Отменить расчёт
                      </button>
                    )}
                    <button
                      type="button"
                      className="btn btn--primary"
                      disabled={jobRunning || !ready}
                      onClick={handleRunPipeline}
                    >
                      {jobRunning
                        ? 'Идёт расчёт…'
                        : done
                        ? 'Пересчитать заново'
                        : 'Запустить реконструкцию'}
                    </button>
                  </div>
                </div>
              </div>
            )}

            {/* ЭТАП 3: РЕЗУЛЬТАТЫ И ИНТЕРАКТИВНЫЙ WEBGL2 RELIGHT */}
            {stage === 'results' && (
              <div>
                <div className="stage-heading" style={{ marginBottom: 14 }}>
                  <div>
                    <div className="eyebrow">Этап 3 / Световая лаборатория</div>
                    <h2 className="stage-title">Результаты и интерактивное освещение</h2>
                    <p className="stage-lead">
                      Перемещайте источник света над образцом в реальном времени (диффузная модель +
                      микрофасетный блик GGX), изучайте 16-битные текстуры и карты диагностики или
                      выгрузите весь набор одним ZIP-архивом.
                    </p>
                  </div>
                  <div style={{ display: 'flex', gap: 10, alignItems: 'center' }}>
                    <button
                      type="button"
                      className="btn btn--primary btn--sm"
                      onClick={handleDownloadZip}
                    >
                      Скачать все карты (.zip)
                    </button>
                  </div>
                </div>

                <div className="result-workbench">
                  <section className="result-stage">
                    <div className="result-modebar">
                      <div className="seg">
                        <button
                          type="button"
                          className={resultMode === 'relight' ? 'on' : ''}
                          onClick={() => setResultMode('relight')}
                        >
                          3D-освещение (Relight)
                        </button>
                        <button
                          type="button"
                          className={resultMode === 'map' ? 'on' : ''}
                          onClick={() => {
                            if (!selectedMap && materialMaps[0]) {
                              setSelectedMap(materialMaps[0].name);
                            }
                            setResultMode('map');
                          }}
                        >
                          Просмотр карт
                        </button>
                      </div>
                      <div className="map-title">
                        {resultMode === 'relight'
                          ? 'Восстановленный PBR-материал под направленным источником света'
                          : selectedMap
                          ? `${resultLabel(selectedMap)[1]} / ${resultLabel(selectedMap)[0]}${
                              selectedFileEntry?.bits === 16 ? ' · 16 бит PNG' : ''
                            }`
                          : 'Выберите карту в библиотеке справа'}
                      </div>
                    </div>

                    {resultMode === 'relight' ? (
                      <div className="relight">
                        <canvas ref={relightCanvasRef} />
                        <div className="relight-hud">
                          двигайте курсор по образцу для управления светом · WebGL2 GGX PBR
                        </div>
                        <div className="relight-ctrls">
                          <div className="ctrl">
                            высота света
                            <input
                              type="range"
                              min={8}
                              max={85}
                              value={rlEl}
                              onChange={(e) => setRlEl(Number(e.target.value))}
                            />
                          </div>
                          <div className="ctrl">
                            фон. свет
                            <input
                              type="range"
                              min={0}
                              max={60}
                              value={rlAmb}
                              onChange={(e) => setRlAmb(Number(e.target.value))}
                            />
                          </div>
                          <div className="ctrl">
                            блик GGX
                            <input
                              type="range"
                              min={0}
                              max={200}
                              value={rlSpec}
                              onChange={(e) => setRlSpec(Number(e.target.value))}
                            />
                          </div>
                          <div className="ctrl">
                            нормали
                            <span className="seg">
                              <button
                                type="button"
                                className={!rlDx ? 'on' : ''}
                                onClick={() => setRlDx(false)}
                              >
                                GL
                              </button>
                              <button
                                type="button"
                                className={rlDx ? 'on' : ''}
                                onClick={() => setRlDx(true)}
                              >
                                DX
                              </button>
                            </span>
                          </div>
                          <div className="ctrl">
                            подложка
                            <span className="seg">
                              <button
                                type="button"
                                className={rlBg === 1 ? 'on' : ''}
                                onClick={() => setRlBg(1)}
                              >
                                сетка
                              </button>
                              <button
                                type="button"
                                className={rlBg === 0 ? 'on' : ''}
                                onClick={() => setRlBg(0)}
                              >
                                тёмная
                              </button>
                            </span>
                          </div>
                          <div className="ctrl">
                            орбита
                            <span className="seg">
                              <button
                                type="button"
                                className={rlOrbit ? 'on' : ''}
                                onClick={() => setRlOrbit((v) => !v)}
                              >
                                {rlOrbit ? '360° вкл' : 'выкл'}
                              </button>
                            </span>
                          </div>
                        </div>
                      </div>
                    ) : (
                      <div className="map-panel">
                        <div className={`map-canvas ${mapBg}`}>
                          {selectedMap && resultUrls[selectedMap] && (
                            <img
                              src={resultUrls[selectedMap]}
                              alt={selectedMap}
                              style={{ transform: `scale(${mapZoom / 100})` }}
                            />
                          )}
                        </div>
                        <div className="map-toolbar">
                          <div className="ctrl">
                            масштаб ({mapZoom}%)
                            <input
                              type="range"
                              min={25}
                              max={300}
                              value={mapZoom}
                              onChange={(e) => setMapZoom(Number(e.target.value))}
                            />
                          </div>
                          <div className="seg">
                            <button
                              type="button"
                              className={mapBg === 'checker' ? 'on' : ''}
                              onClick={() => setMapBg('checker')}
                            >
                              сетка
                            </button>
                            <button
                              type="button"
                              className={mapBg === 'dark' ? 'on' : ''}
                              onClick={() => setMapBg('dark')}
                            >
                              тёмная
                            </button>
                          </div>
                          {selectedFileEntry && (
                            <button
                              type="button"
                              className="btn btn--sm btn--primary"
                              onClick={() =>
                                downloadBlob(
                                  selectedFileEntry.data,
                                  selectedFileEntry.name.replace(/\//g, '_'),
                                  'image/png'
                                )
                              }
                            >
                              Скачать {selectedFileEntry.bits === 16 ? '16-бит ' : ''}PNG (
                              {formatBytes(selectedFileEntry.bytes)})
                            </button>
                          )}
                        </div>
                      </div>
                    )}
                  </section>

                  <aside className="result-library">
                    <div className="result-library-head">
                      <div className="eyebrow">Библиотека карт</div>
                      <span>{pngFiles.length} изобр.</span>
                    </div>

                    <details open>
                      <summary>
                        Карты материала <span>{materialMaps.length}</span>
                      </summary>
                      <div className="result-thumbs">
                        {materialMaps.map((f) => {
                          const [label] = resultLabel(f.name);
                          return (
                            <button
                              key={f.name}
                              type="button"
                              className={`result-thumb ${
                                resultMode === 'map' && selectedMap === f.name ? 'on' : ''
                              }`}
                              title={label}
                              onClick={() => {
                                setSelectedMap(f.name);
                                setMapZoom(100);
                                setResultMode('map');
                              }}
                            >
                              <img src={resultUrls[f.name]} alt={label} />
                              <span>{label}</span>
                              <small>
                                {f.bits === 16 ? '16 бит · ' : ''}
                                {formatBytes(f.bytes)}
                              </small>
                            </button>
                          );
                        })}
                      </div>
                    </details>

                    <details open>
                      <summary>
                        Диагностика и QA <span>{qaMaps.length}</span>
                      </summary>
                      <div className="result-thumbs">
                        {qaMaps.map((f) => {
                          const [label] = resultLabel(f.name);
                          return (
                            <button
                              key={f.name}
                              type="button"
                              className={`result-thumb ${
                                resultMode === 'map' && selectedMap === f.name ? 'on' : ''
                              }`}
                              title={label}
                              onClick={() => {
                                setSelectedMap(f.name);
                                setMapZoom(100);
                                setResultMode('map');
                              }}
                            >
                              <img src={resultUrls[f.name]} alt={label} />
                              <span>{label}</span>
                              <small>{formatBytes(f.bytes)}</small>
                            </button>
                          );
                        })}
                      </div>
                    </details>

                    {reportFile && (
                      <button
                        type="button"
                        className="report-link"
                        onClick={() =>
                          downloadBlob(reportFile.data, 'report.txt', 'text/plain;charset=utf-8')
                        }
                      >
                        <span>Отчёт QA (report.txt)</span>
                        <small>Скачать векторы света и таблицу невязок</small>
                      </button>
                    )}
                  </aside>
                </div>
              </div>
            )}
          </main>

          {/* ПАНЕЛЬ ТЕЛЕМЕТРИИ */}
          <aside className="telemetry">
            <div className="tel-head">ТЕЛЕМЕТРИЯ</div>
            <div className="tel-body">
              <div className="tel-group">
                <div className="tel-k">Браузерное ядро</div>
                <div className="tel-row">
                  <span>среда</span>
                  <span className="v">Web Worker + WebGL2</span>
                </div>
                <div className="tel-row">
                  <span>приватность</span>
                  <span className="v">100% локально (офлайн)</span>
                </div>
                <div className="tel-row">
                  <span>глубина цвета</span>
                  <span className="v">{currentSession.config.output.normal_bits} бит PNG</span>
                </div>
              </div>

              <div className="tel-group">
                <div className="tel-k">Сессия</div>
                <div className="tel-row">
                  <span>название</span>
                  <span className="v">{currentSession.name}</span>
                </div>
                <div className="tel-row">
                  <span>статус</span>
                  <span className="v">
                    {jobRunning ? 'в расчёте' : formatStatusTag(currentSession.status)}
                  </span>
                </div>
                <div className="tel-row">
                  <span>сканы</span>
                  <span className="dots">
                    {PRIMARY_ROLES.map((r, idx) => (
                      <div
                        key={r}
                        className={`dot ${currentSession.scans[r] ? 'done' : ''}`}
                        title={r}
                      >
                        {idx}
                      </div>
                    ))}
                  </span>
                </div>
              </div>

              {currentSession.summary && (
                <div className="tel-group">
                  <div className="tel-k">Векторы света L[k]</div>
                  <div className="lvec">
                    {lightVectors(
                      currentSession.summary.az0,
                      currentSession.summary.el,
                      currentSession.summary.thetas
                    ).map((v, i) => (
                      <React.Fragment key={i}>
                        <span>L{i}</span>
                        <span>
                          <span className="cx">{v.x}</span>{' '}
                          <span className="cy">{v.y}</span>{' '}
                          <span className="cz">{v.z}</span>
                        </span>
                      </React.Fragment>
                    ))}
                  </div>
                  <div className="tel-row">
                    <span className="tel-k">az0 / el</span>
                    <span className="v">
                      {currentSession.summary.az0.toFixed(1)}° /{' '}
                      {currentSession.summary.el.toFixed(1)}°
                    </span>
                  </div>
                  <div className="tel-row">
                    <span className="tel-k">сторона лампы</span>
                    <span className="v">
                      {formatLightSide(currentSession.summary.light_side)} (
                      {formatLightMode(currentSession.summary.light_side_mode)})
                    </span>
                  </div>
                  <div className="tel-row">
                    <span className="tel-k">невязки</span>
                    <span className="v">
                      {currentSession.summary.residual_means.map((x) => x.toFixed(3)).join(' ')}
                    </span>
                  </div>
                </div>
              )}
            </div>

            <div className="log-drawer">
              <button
                type="button"
                className="log-toggle"
                aria-expanded={logOpen}
                onClick={() => setLogOpen((v) => !v)}
              >
                <span className="chev">&#9656;</span> Журнал пайплайна ({logs.length})
              </button>
              {logOpen && (
                <pre ref={logConsoleRef} className="log-console">
                  {logs.map((line, i) => {
                    const cls = /\[error|fail|ошибка/i.test(line)
                      ? 'err'
                      : /\[done|ok|saved|complete|готово/i.test(line)
                      ? 'ok'
                      : /\[calib|\[solve|residual/i.test(line)
                      ? 'warn'
                      : '';
                    return (
                      <React.Fragment key={i}>
                        <span className={cls}>{line}</span>
                        {'\n'}
                      </React.Fragment>
                    );
                  })}
                </pre>
              )}
            </div>
          </aside>
        </div>
      )}

      {/* МОДАЛЬНЫЕ ОКНА */}
      {newModalOpen && (
        <div className="modal-backdrop">
          <form className="modal" onSubmit={handleCreateSession}>
            <div className="eyebrow">Новая сессия</div>
            <h2>Название образца</h2>
            <p>Исходные сканы и рассчитанные 16-битные карты сохраняются локально в браузере.</p>
            <label className="modal-label" htmlFor="specimen-name">
              Имя образца
            </label>
            <input
              id="specimen-name"
              type="text"
              maxLength={80}
              autoFocus
              placeholder="например, Кленовый лист"
              value={newName}
              onChange={(e) => setNewName(e.target.value)}
            />
            <div className="modal-actions">
              <button
                type="button"
                className="btn btn--ghost"
                onClick={() => setNewModalOpen(false)}
              >
                Отмена
              </button>
              <button type="submit" className="btn btn--primary">
                Создать сессию
              </button>
            </div>
          </form>
        </div>
      )}

      {renameTarget && (
        <div className="modal-backdrop">
          <form
            className="modal"
            onSubmit={async (e) => {
              e.preventDefault();
              if (!renameValue.trim()) return;
              await renameSession(renameTarget.id, renameValue);
              setRenameTarget(null);
              await refreshSessions();
            }}
          >
            <div className="eyebrow">Библиотека сессий</div>
            <h2>Переименовать сессию</h2>
            <p>Изменится только отображаемое имя; все сканы и готовые текстуры сохранятся.</p>
            <label className="modal-label" htmlFor="rename-input">
              Новое название
            </label>
            <input
              id="rename-input"
              type="text"
              maxLength={80}
              autoFocus
              value={renameValue}
              onChange={(e) => setRenameValue(e.target.value)}
            />
            <div className="modal-actions">
              <button
                type="button"
                className="btn btn--ghost"
                onClick={() => setRenameTarget(null)}
              >
                Отмена
              </button>
              <button type="submit" className="btn btn--primary">
                Сохранить
              </button>
            </div>
          </form>
        </div>
      )}

      {deleteTarget && (
        <div className="modal-backdrop">
          <div className="modal" role="alertdialog" aria-modal="true">
            <div className="eyebrow">Удаление сессии</div>
            <h2>Удалить «{deleteTarget.name}»?</h2>
            <p>
              Сессия вместе с сохранёнными в IndexedDB исходными сканами и текстурами будет удалена
              безвозвратно.
            </p>
            <div className="modal-actions">
              <button
                type="button"
                className="btn btn--ghost"
                onClick={() => setDeleteTarget(null)}
              >
                Отмена
              </button>
              <button
                type="button"
                className="btn btn--danger"
                onClick={async () => {
                  await deleteSession(deleteTarget.id);
                  setDeleteTarget(null);
                  await refreshSessions();
                }}
              >
                Удалить сессию
              </button>
            </div>
          </div>
        </div>
      )}

      {resetModalOpen && (
        <div className="modal-backdrop">
          <div className="modal" role="alertdialog" aria-modal="true">
            <div className="eyebrow">Очистка сканов</div>
            <h2>Удалить все загруженные сканы?</h2>
            <p>Будут очищены слоты k0–k3 и все дополнительные калибровочные файлы этой сессии.</p>
            <div className="modal-actions">
              <button
                type="button"
                className="btn btn--ghost"
                onClick={() => setResetModalOpen(false)}
              >
                Оставить
              </button>
              <button type="button" className="btn btn--danger" onClick={handleResetScans}>
                Очистить сканы
              </button>
            </div>
          </div>
        </div>
      )}
    </>
  );
}

/* ---- Вспомогательные компоненты ------------------------------------------ */

function ScanSlotCard(props: {
  role: ScanRole;
  label: string;
  info?: { name: string; bytes: number; source: string };
  previewUrl?: string;
  dragOver: boolean;
  onDragState: (over: boolean) => void;
  onSelectFile: (f: File) => void;
  onRemove: () => void;
}) {
  const inputRef = useRef<HTMLInputElement | null>(null);
  const done = Boolean(props.info);

  return (
    <div
      className={`slot ${done ? 'done' : ''} ${props.dragOver ? 'drag-over' : ''}`}
      onDragOver={(e) => {
        e.preventDefault();
        props.onDragState(true);
      }}
      onDragLeave={() => props.onDragState(false)}
      onDrop={(e) => {
        e.preventDefault();
        props.onDragState(false);
        const f = e.dataTransfer.files?.[0];
        if (f) props.onSelectFile(f);
      }}
    >
      <div className="slot-cap">
        <span>{props.label}</span>
        {props.info ? (
          <span className="slot-mode">{formatSourceLabel(props.info.source)}</span>
        ) : (
          <span className="led" />
        )}
      </div>
      <div className="slot-body">
        {done && props.previewUrl ? (
          <>
            <img src={props.previewUrl} alt={props.role} />
            <div className="slot-actions">
              <button
                type="button"
                className="btn btn--sm"
                onClick={() => inputRef.current?.click()}
              >
                Заменить
              </button>
              <button
                type="button"
                className="btn btn--sm btn--danger"
                onClick={props.onRemove}
              >
                Удалить
              </button>
            </div>
          </>
        ) : (
          <div className="slot-hint">
            <span>перетащите скан или</span>
            <button
              type="button"
              className="btn btn--sm btn--ghost"
              onClick={() => inputRef.current?.click()}
            >
              Выбрать файл
            </button>
          </div>
        )}
        <input
          ref={inputRef}
          hidden
          type="file"
          accept=".png,.tif,.tiff,.bmp,.jpg,.jpeg,.webp,image/*"
          onChange={(e) => {
            const f = e.target.files?.[0];
            if (f) props.onSelectFile(f);
            e.target.value = '';
          }}
        />
      </div>
    </div>
  );
}

function ToggleField(props: {
  label: string;
  note: string;
  checked: boolean;
  disabled?: boolean;
  onChange: (v: boolean) => void;
}) {
  return (
    <div className="field">
      <div className="lab">
        <b>{props.label}</b>
        <small>{props.note}</small>
      </div>
      <button
        type="button"
        role="switch"
        aria-checked={props.checked}
        aria-label={props.label}
        disabled={props.disabled}
        className="tgl"
        onClick={() => props.onChange(!props.checked)}
      />
    </div>
  );
}

function SelectField(props: {
  label: string;
  note: string;
  value: string;
  options: [string, string][];
  disabled?: boolean;
  onChange: (v: string) => void;
}) {
  return (
    <div className="field">
      <div className="lab">
        <b>{props.label}</b>
        <small>{props.note}</small>
      </div>
      <select
        aria-label={props.label}
        value={props.value}
        disabled={props.disabled}
        onChange={(e) => props.onChange(e.target.value)}
      >
        {props.options.map(([val, text]) => (
          <option key={val} value={val}>
            {text}
          </option>
        ))}
      </select>
    </div>
  );
}

function NumberField(props: {
  label: string;
  note: string;
  value: number;
  step?: number;
  min?: number;
  max?: number;
  disabled?: boolean;
  onChange: (v: number) => void;
}) {
  return (
    <div className="field">
      <div className="lab">
        <b>{props.label}</b>
        <small>{props.note}</small>
      </div>
      <input
        type="number"
        aria-label={props.label}
        value={props.value}
        step={props.step ?? 1}
        min={props.min}
        max={props.max}
        disabled={props.disabled}
        onChange={(e) => {
          const n = Number(e.target.value);
          if (Number.isFinite(n)) props.onChange(n);
        }}
      />
    </div>
  );
}

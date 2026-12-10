import { del, get, set } from 'idb-keyval';
import {
  DEFAULT_CONFIG,
  PRIMARY_ROLES,
  type OutputFileEntry,
  type PipelineConfig,
  type RunSummary,
  type ScanRole,
} from '../pipeline/types';

export interface StoredScanFile {
  role: ScanRole;
  name: string;
  bytes: Uint8Array;
  source: 'uploaded' | 'sample' | 'synthetic';
  addedAt: string;
}

export interface SessionMeta {
  id: string;
  name: string;
  created: string;
  updated: string;
  status: 'empty' | 'ready' | 'done';
  scans: Partial<Record<ScanRole, { name: string; bytes: number; source: string }>>;
  config: PipelineConfig;
  summary: RunSummary | null;
}

const INDEX_KEY = 'lumen-ps-web:sessions-v1';
const scansKey = (sid: string, role: ScanRole) => `lumen-ps-web:scan:${sid}:${role}`;
const resultsKey = (sid: string) => `lumen-ps-web:results:${sid}`;

export async function listSessions(): Promise<SessionMeta[]> {
  const list = (await get<SessionMeta[]>(INDEX_KEY)) ?? [];
  return list.sort((a, b) => b.updated.localeCompare(a.updated));
}

async function saveSessionList(list: SessionMeta[]): Promise<void> {
  await set(INDEX_KEY, list);
}

export function isReadyToRun(meta: SessionMeta): boolean {
  return PRIMARY_ROLES.every((r) => Boolean(meta.scans[r]));
}

export async function createSession(name: string): Promise<SessionMeta> {
  const cleanName = name.trim() || 'Образец без названия';
  const slug = cleanName
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, '-')
    .replace(/^-|-$/g, '')
    .slice(0, 28);
  const stamp = new Date().toISOString().replace(/[-:T.Z]/g, '').slice(0, 14);
  const rand = Math.random().toString(36).slice(2, 6);
  const id = `${slug || 'session'}-${stamp}-${rand}`;
  const now = new Date().toISOString();

  const meta: SessionMeta = {
    id,
    name: cleanName,
    created: now,
    updated: now,
    status: 'empty',
    scans: {},
    config: structuredClone(DEFAULT_CONFIG),
    summary: null,
  };

  const list = await listSessions();
  list.unshift(meta);
  await saveSessionList(list);
  return meta;
}

export async function getSession(sid: string): Promise<SessionMeta | null> {
  const list = await listSessions();
  return list.find((s) => s.id === sid) ?? null;
}

export async function updateSessionMeta(
  sid: string,
  updater: (meta: SessionMeta) => SessionMeta
): Promise<SessionMeta> {
  const list = await listSessions();
  const idx = list.findIndex((s) => s.id === sid);
  if (idx === -1) throw new Error('Session not found');
  const updated = updater(structuredClone(list[idx]));
  updated.updated = new Date().toISOString();
  list[idx] = updated;
  await saveSessionList(list);
  return updated;
}

export async function renameSession(sid: string, name: string): Promise<SessionMeta> {
  const clean = name.trim();
  if (!clean) throw new Error('Название сессии не может быть пустым.');
  return updateSessionMeta(sid, (m) => ({ ...m, name: clean }));
}

export async function deleteSession(sid: string): Promise<void> {
  const list = await listSessions();
  const next = list.filter((s) => s.id !== sid);
  await saveSessionList(next);
  const allRoles: ScanRole[] = ['k0', 'k1', 'k2', 'k3', 'flat', 'calib0', 'calib90'];
  await Promise.all([
    ...allRoles.map((r) => del(scansKey(sid, r))),
    del(resultsKey(sid)),
  ]);
}

export async function putScanFile(
  sid: string,
  role: ScanRole,
  name: string,
  bytes: Uint8Array,
  source: StoredScanFile['source'] = 'uploaded'
): Promise<SessionMeta> {
  const entry: StoredScanFile = {
    role,
    name,
    bytes,
    source,
    addedAt: new Date().toISOString(),
  };
  await set(scansKey(sid, role), entry);

  return updateSessionMeta(sid, (meta) => {
    meta.scans[role] = { name, bytes: bytes.byteLength, source };
    if (meta.status !== 'done') {
      meta.status = isReadyToRun(meta) ? 'ready' : 'empty';
    }
    return meta;
  });
}

export async function removeScanFile(sid: string, role: ScanRole): Promise<SessionMeta> {
  await del(scansKey(sid, role));
  return updateSessionMeta(sid, (meta) => {
    delete meta.scans[role];
    if (!isReadyToRun(meta)) {
      meta.status = 'empty';
    } else if (meta.status !== 'done') {
      meta.status = 'ready';
    }
    return meta;
  });
}

export async function resetAllScans(sid: string): Promise<SessionMeta> {
  const allRoles: ScanRole[] = ['k0', 'k1', 'k2', 'k3', 'flat', 'calib0', 'calib90'];
  await Promise.all(allRoles.map((r) => del(scansKey(sid, r))));
  return updateSessionMeta(sid, (meta) => {
    meta.scans = {};
    meta.status = meta.summary ? 'done' : 'empty';
    return meta;
  });
}

export async function getScanFile(sid: string, role: ScanRole): Promise<StoredScanFile | null> {
  return (await get<StoredScanFile>(scansKey(sid, role))) ?? null;
}

export async function saveSessionResults(
  sid: string,
  summary: RunSummary,
  files: OutputFileEntry[]
): Promise<SessionMeta> {
  await set(resultsKey(sid), files);
  return updateSessionMeta(sid, (meta) => {
    meta.summary = summary;
    meta.status = 'done';
    return meta;
  });
}

export async function getSessionResults(sid: string): Promise<OutputFileEntry[]> {
  return (await get<OutputFileEntry[]>(resultsKey(sid))) ?? [];
}

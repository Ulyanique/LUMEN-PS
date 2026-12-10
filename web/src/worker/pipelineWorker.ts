import { CancelledError, runPipeline, type PipelineInputs } from '../pipeline/runner';
import type { OutputFileEntry, PipelineConfig, RunSummary } from '../pipeline/types';

export type WorkerRequest =
  | {
      type: 'run';
      jobId: string;
      config: PipelineConfig;
      inputs: PipelineInputs;
    }
  | {
      type: 'cancel';
      jobId: string;
    };

export type WorkerResponse =
  | {
      type: 'log';
      jobId: string;
      line: string;
    }
  | {
      type: 'done';
      jobId: string;
      summary: RunSummary;
      files: OutputFileEntry[];
    }
  | {
      type: 'error';
      jobId: string;
      error: string;
      cancelled?: boolean;
    };

let cancelledJobId: string | null = null;

self.onmessage = async (event: MessageEvent<WorkerRequest>) => {
  const msg = event.data;
  if (msg.type === 'cancel') {
    cancelledJobId = msg.jobId;
    return;
  }

  if (msg.type === 'run') {
    const { jobId, config, inputs } = msg;
    const checkCancelled = () => {
      if (cancelledJobId === jobId) {
        throw new CancelledError();
      }
    };

    try {
      const result = await runPipeline(
        config,
        inputs,
        (line) => {
          const logMsg: WorkerResponse = { type: 'log', jobId, line };
          self.postMessage(logMsg);
        },
        checkCancelled
      );

      const transferables: Transferable[] = [];
      for (const f of result.files) {
        if (f.data.buffer) transferables.push(f.data.buffer);
        if (f.previewData?.buffer) transferables.push(f.previewData.buffer);
      }

      const doneMsg: WorkerResponse = {
        type: 'done',
        jobId,
        summary: result.summary,
        files: result.files,
      };
      (self as unknown as DedicatedWorkerGlobalScope).postMessage(doneMsg, transferables);
    } catch (err) {
      const isCancel = err instanceof CancelledError;
      const errMsg: WorkerResponse = {
        type: 'error',
        jobId,
        error: err instanceof Error ? err.message : String(err),
        cancelled: isCancel,
      };
      self.postMessage(errMsg);
    }
  }
};

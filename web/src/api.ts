export interface GenerationJob {
  id: string;
  filename: string;
  style: 'baroque' | 'romantic';
  status: 'queued' | 'generating' | 'rendering' | 'completed' | 'failed';
  message: string;
  input_note_count: number;
  input_duration_seconds: number;
  audio_status: 'pending' | 'ready' | 'failed';
  audio_error: string | null;
  total_output_notes: number | null;
  melody_notes_matched: number | null;
  accompaniment_notes: number | null;
  error: string | null;
  midi_url?: string;
  wav_url?: string;
}

export interface InputPreview {
  id: string;
  filename: string;
  status: 'queued' | 'rendering' | 'ready' | 'failed';
  input_note_count: number;
  input_duration_seconds: number;
  error: string | null;
  wav_url?: string;
}

export class ServiceRequestError extends Error {
  constructor(message: string, readonly status: number) {
    super(message);
    this.name = 'ServiceRequestError';
  }
}

async function responseError(response: Response): Promise<Error> {
  let detail = `Local inference service returned ${response.status}.`;
  try {
    const body = await response.json() as { error?: string };
    if (body.error) detail = body.error;
  } catch {
    // Keep the HTTP status as an actionable fallback for non-JSON responses.
  }
  return new ServiceRequestError(detail, response.status);
}

export async function getServiceHealth(): Promise<{
  status: string;
  mode: string;
  demo_ready: boolean | null;
}> {
  const response = await fetch('/api/health');
  if (!response.ok) throw await responseError(response);
  return response.json() as Promise<{
    status: string;
    mode: string;
    demo_ready: boolean | null;
  }>;
}

export async function submitGeneration(
  file: File,
  style: 'baroque' | 'romantic',
): Promise<GenerationJob> {
  const response = await fetch(`/api/jobs?style=${style}`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/octet-stream',
      'X-Upload-Filename': encodeURIComponent(file.name),
    },
    body: file,
  });
  if (!response.ok) throw await responseError(response);
  return response.json() as Promise<GenerationJob>;
}

export async function submitInputPreview(file: File): Promise<InputPreview> {
  const response = await fetch('/api/previews', {
    method: 'POST',
    headers: {
      'Content-Type': 'application/octet-stream',
      'X-Upload-Filename': encodeURIComponent(file.name),
    },
    body: file,
  });
  if (!response.ok) throw await responseError(response);
  return response.json() as Promise<InputPreview>;
}

export async function getInputPreview(previewId: string): Promise<InputPreview> {
  const response = await fetch(`/api/previews/${encodeURIComponent(previewId)}`);
  if (!response.ok) throw await responseError(response);
  return response.json() as Promise<InputPreview>;
}

export async function getGenerationJob(jobId: string): Promise<GenerationJob> {
  const response = await fetch(`/api/jobs/${encodeURIComponent(jobId)}`);
  if (!response.ok) throw await responseError(response);
  return response.json() as Promise<GenerationJob>;
}

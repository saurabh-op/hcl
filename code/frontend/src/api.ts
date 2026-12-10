// Calls to the ResearchIQ backend. The base URL comes from frontend/.env.local (VITE_API_URL).

const API_URL = import.meta.env.VITE_API_URL ?? 'http://127.0.0.1:8000'

export type UploadStatus = 'queued' | 'duplicate' | 'rejected'
export type PaperStatus = 'queued' | 'processing' | 'ready' | 'failed'

export interface UploadResult {
  filename: string
  status: UploadStatus
  paper_id?: string
  message?: string
}

export interface Paper {
  id: string
  filename: string
  file_type: string
  page_count: number | null
  chunk_count: number
  status: PaperStatus
  error_message: string | null
  created_at: string
}

export interface Health {
  status: string
  database: 'ready' | 'unavailable'
  gemini_key_configured: boolean
}

// Turn a failed response into a readable message (FastAPI puts it in "detail")
async function readError(response: Response): Promise<string> {
  try {
    const body = await response.json()
    if (typeof body.detail === 'string') return body.detail
  } catch {
    // response was not JSON
  }
  return `Request failed (${response.status})`
}

export async function getHealth(): Promise<Health> {
  const response = await fetch(`${API_URL}/health`)
  if (!response.ok) throw new Error(await readError(response))
  return response.json()
}

export async function uploadFiles(files: File[]): Promise<UploadResult[]> {
  const formData = new FormData()
  files.forEach((file) => formData.append('files', file))

  const response = await fetch(`${API_URL}/papers`, { method: 'POST', body: formData })
  if (!response.ok) throw new Error(await readError(response))
  const body = await response.json()
  return body.results
}

export async function listPapers(): Promise<Paper[]> {
  const response = await fetch(`${API_URL}/papers`)
  if (!response.ok) throw new Error(await readError(response))
  const body = await response.json()
  return body.papers
}

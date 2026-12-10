import { useCallback, useEffect, useRef, useState } from 'react'
import type { ChangeEvent, DragEvent } from 'react'
import { getHealth, listPapers, uploadFiles } from './api'
import type { Health, Paper, UploadResult } from './api'
import './App.css'

// Must match SUPPORTED_EXTENSIONS in backend/app/file_validation.py
const ACCEPTED_EXTENSIONS = '.pdf,.png,.jpg,.jpeg,.txt,.md'
const POLL_INTERVAL_MS = 3000

function formatSize(bytes: number): string {
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(0)} KB`
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`
}

function App() {
  const [selectedFiles, setSelectedFiles] = useState<File[]>([])
  const [isUploading, setIsUploading] = useState(false)
  const [isDragging, setIsDragging] = useState(false)
  const [uploadResults, setUploadResults] = useState<UploadResult[]>([])
  const [papers, setPapers] = useState<Paper[]>([])
  const [health, setHealth] = useState<Health | null>(null)
  const [errorMessage, setErrorMessage] = useState('')
  const fileInputRef = useRef<HTMLInputElement>(null)

  const refreshPapers = useCallback(async () => {
    try {
      setPapers(await listPapers())
    } catch (error) {
      setErrorMessage((error as Error).message)
    }
  }, [])

  // On load: check backend status, then load the paper list
  useEffect(() => {
    getHealth()
      .then((result) => {
        setHealth(result)
        if (result.database === 'ready') refreshPapers()
      })
      .catch(() => setErrorMessage('Cannot reach the backend. Is it running?'))
  }, [refreshPapers])

  // While any paper is still being processed, poll its status
  const hasPendingPapers = papers.some((paper) => paper.status === 'queued' || paper.status === 'processing')
  useEffect(() => {
    if (!hasPendingPapers) return
    const timer = setInterval(refreshPapers, POLL_INTERVAL_MS)
    return () => clearInterval(timer)
  }, [hasPendingPapers, refreshPapers])

  // Add files without duplicates (same name + size counts as the same file)
  function addFiles(newFiles: FileList | null) {
    if (!newFiles) return
    setSelectedFiles((current) => {
      const existingKeys = new Set(current.map((file) => `${file.name}-${file.size}`))
      const unique = Array.from(newFiles).filter((file) => !existingKeys.has(`${file.name}-${file.size}`))
      return [...current, ...unique]
    })
  }

  function handleFileInput(event: ChangeEvent<HTMLInputElement>) {
    addFiles(event.target.files)
    event.target.value = '' // allow selecting the same file again later
  }

  function handleDrop(event: DragEvent<HTMLDivElement>) {
    event.preventDefault()
    setIsDragging(false)
    addFiles(event.dataTransfer.files)
  }

  function removeFile(index: number) {
    setSelectedFiles((current) => current.filter((_, i) => i !== index))
  }

  async function handleUpload() {
    if (selectedFiles.length === 0) return
    setIsUploading(true)
    setErrorMessage('')
    try {
      setUploadResults(await uploadFiles(selectedFiles))
      setSelectedFiles([])
      await refreshPapers()
    } catch (error) {
      setErrorMessage((error as Error).message)
    } finally {
      setIsUploading(false)
    }
  }

  return (
    <main className="app">
      <header>
        <h1>ResearchIQ</h1>
        <p className="subtitle">Upload research papers to chunk and embed them for search.</p>
        {health && (
          <p className="health">
            Database: <strong>{health.database}</strong> · Gemini key:{' '}
            <strong>{health.gemini_key_configured ? 'configured' : 'missing'}</strong>
          </p>
        )}
      </header>

      {errorMessage && <div className="error-banner">{errorMessage}</div>}

      <section className="card">
        <h2>Upload files</h2>
        <div
          className={`drop-zone ${isDragging ? 'dragging' : ''}`}
          onClick={() => fileInputRef.current?.click()}
          onDragOver={(event) => {
            event.preventDefault()
            setIsDragging(true)
          }}
          onDragLeave={() => setIsDragging(false)}
          onDrop={handleDrop}
        >
          <p>Drag files here or click to choose</p>
          <p className="hint">PDF, PNG, JPG, TXT, MD · several files at once</p>
          <input
            ref={fileInputRef}
            type="file"
            multiple
            accept={ACCEPTED_EXTENSIONS}
            onChange={handleFileInput}
            hidden
          />
        </div>

        {selectedFiles.length > 0 && (
          <ul className="file-list">
            {selectedFiles.map((file, index) => (
              <li key={`${file.name}-${file.size}`}>
                <span>{file.name}</span>
                <span className="muted">{formatSize(file.size)}</span>
                <button type="button" className="link-button" onClick={() => removeFile(index)}>
                  Remove
                </button>
              </li>
            ))}
          </ul>
        )}

        <button
          type="button"
          className="primary-button"
          disabled={selectedFiles.length === 0 || isUploading}
          onClick={handleUpload}
        >
          {isUploading ? 'Uploading…' : `Upload ${selectedFiles.length || ''} file${selectedFiles.length === 1 ? '' : 's'}`}
        </button>

        {uploadResults.length > 0 && (
          <ul className="result-list">
            {uploadResults.map((result, index) => (
              <li key={`${result.filename}-${index}`}>
                <span className={`badge badge-${result.status}`}>{result.status}</span>
                <span>{result.filename}</span>
                {result.message && <span className="muted">{result.message}</span>}
              </li>
            ))}
          </ul>
        )}
      </section>

      <section className="card">
        <div className="card-header">
          <h2>Papers</h2>
          <button type="button" className="link-button" onClick={refreshPapers}>
            Refresh
          </button>
        </div>
        {papers.length === 0 ? (
          <p className="muted">No papers uploaded yet.</p>
        ) : (
          <table>
            <thead>
              <tr>
                <th>File</th>
                <th>Type</th>
                <th>Status</th>
                <th>Pages</th>
                <th>Chunks</th>
              </tr>
            </thead>
            <tbody>
              {papers.map((paper) => (
                <tr key={paper.id}>
                  <td>{paper.filename}</td>
                  <td>{paper.file_type}</td>
                  <td>
                    <span className={`badge badge-${paper.status}`}>{paper.status}</span>
                    {paper.error_message && <div className="muted">{paper.error_message}</div>}
                  </td>
                  <td>{paper.page_count ?? '–'}</td>
                  <td>{paper.chunk_count}</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </section>
    </main>
  )
}

export default App

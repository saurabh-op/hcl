import { useCallback, useEffect, useRef, useState } from 'react'
import type { ChangeEvent, DragEvent, FormEvent } from 'react'
import { askQuestion, clearPendingPapers, getChat, getHealth, listPapers, uploadFiles } from './api'
import type { ChatMode, ChatSource, ChatTurn, Health, Paper, UploadResult } from './api'
import './App.css'

// Must match SUPPORTED_EXTENSIONS in backend/app/file_validation.py
const ACCEPTED_EXTENSIONS = '.pdf,.png,.jpg,.jpeg,.txt,.md'
const POLL_INTERVAL_MS = 3000
const CHAT_ID_STORAGE_KEY = 'researchiq.chatId'

function getOrCreateChatId(): string {
  const storedId = localStorage.getItem(CHAT_ID_STORAGE_KEY)
  if (storedId) return storedId
  const chatId = crypto.randomUUID()
  localStorage.setItem(CHAT_ID_STORAGE_KEY, chatId)
  return chatId
}

function formatSourcePages(source: ChatSource): string {
  if (source.page_start === null) return ''
  if (source.page_start === source.page_end) return `p. ${source.page_start}`
  return `pp. ${source.page_start}-${source.page_end}`
}

function getCitedSources(turn: ChatTurn): ChatSource[] {
  const citedLabels = new Set(
    [...turn.answer.matchAll(/\[(S\d+)\]/g)].map((match) => match[1] ?? ''),
  )
  return turn.sources.filter((source) => citedLabels.has(source.label))
}

function formatSize(bytes: number): string {
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(0)} KB`
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`
}

function App() {
  const [selectedFiles, setSelectedFiles] = useState<File[]>([])
  const [isUploading, setIsUploading] = useState(false)
  const [isClearingQueue, setIsClearingQueue] = useState(false)
  const [isDragging, setIsDragging] = useState(false)
  const [uploadResults, setUploadResults] = useState<UploadResult[]>([])
  const [successMessage, setSuccessMessage] = useState('')
  const [papers, setPapers] = useState<Paper[]>([])
  const [question, setQuestion] = useState('')
  const [chatId, setChatId] = useState(getOrCreateChatId)
  const [chatTurns, setChatTurns] = useState<ChatTurn[]>([])
  const [selectedPaperIds, setSelectedPaperIds] = useState<string[]>([])
  const [isAsking, setIsAsking] = useState(false)
  const [isChatLoading, setIsChatLoading] = useState(true)
  const [health, setHealth] = useState<Health | null>(null)
  const [errorMessage, setErrorMessage] = useState('')
  const fileInputRef = useRef<HTMLInputElement>(null)
  const paperSelectionInitialized = useRef(false)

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

  useEffect(() => {
    let cancelled = false
    getChat(chatId)
      .then((conversation) => {
        if (cancelled) return
        setChatTurns(conversation.turns)
        setSelectedPaperIds(conversation.paper_ids)
        paperSelectionInitialized.current = false
      })
      .catch((error) => {
        if (cancelled) return
        setChatTurns([])
        setSelectedPaperIds([])
        paperSelectionInitialized.current = false
        setErrorMessage((error as Error).message)
      })
      .finally(() => {
        if (!cancelled) setIsChatLoading(false)
      })
    return () => {
      cancelled = true
    }
  }, [chatId])

  const readyPapers = papers.filter((paper) => paper.status === 'ready')
  const readyPaperIds = readyPapers.map((paper) => paper.id)
  const checkedReadyPaperIds = selectedPaperIds.filter((paperId) => readyPaperIds.includes(paperId))
  const chatPaperIds = checkedReadyPaperIds.length > 0 ? checkedReadyPaperIds : readyPaperIds
  useEffect(() => {
    if (isChatLoading) return
    const readyIds = new Set(papers.filter((paper) => paper.status === 'ready').map((paper) => paper.id))
    if (readyIds.size === 0) return
    setSelectedPaperIds((current) => {
      const available = current.filter((paperId) => readyIds.has(paperId))
      if (paperSelectionInitialized.current) return available
      paperSelectionInitialized.current = true
      return available.length > 0 ? available : [...readyIds]
    })
  }, [isChatLoading, papers])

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
    const files = Array.from(newFiles)
    setSelectedFiles((current) => {
      const existingKeys = new Set(current.map((file) => `${file.name}-${file.size}`))
      const unique = files.filter((file) => !existingKeys.has(`${file.name}-${file.size}`))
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

  async function handleClearPending() {
    const confirmed = window.confirm(
      'Clear all queued or processing papers in the shared Supabase database? ' +
      'Their chunks and uploaded files will be removed. Completed papers will stay.',
    )
    if (!confirmed) return

    setIsClearingQueue(true)
    setErrorMessage('')
    setSuccessMessage('')
    try {
      const result = await clearPendingPapers()
      setSelectedFiles([])
      setUploadResults([])
      const processingNotice = result.processing_count > 0
        ? ` ${result.processing_count} active job(s) will stop at the next cancellation check.`
        : ''
      const cleanupNotice = result.cleanup_failures > 0
        ? ` Could not remove ${result.cleanup_failures} local file(s); check backend logs.`
        : ''
      setSuccessMessage(
        result.cleared_count === 0
          ? 'There were no queued or processing papers to clear.'
          : `Removed ${result.cleared_count} queued/processing paper(s).${processingNotice}${cleanupNotice}`,
      )
      await refreshPapers()
    } catch (error) {
      setErrorMessage((error as Error).message)
    } finally {
      setIsClearingQueue(false)
    }
  }

  async function sendChat(prompt: string, mode: ChatMode) {
    if (!prompt || chatPaperIds.length === 0 || isAsking) return
    if (mode === 'comparison' && chatPaperIds.length < 2) {
      setErrorMessage('Select at least two ready papers to compare.')
      return
    }

    setIsAsking(true)
    setErrorMessage('')
    try {
      const response = await askQuestion(chatId, prompt, chatPaperIds, mode)
      setChatTurns(response.turns)
      setQuestion('')
    } catch (error) {
      setErrorMessage((error as Error).message)
    } finally {
      setIsAsking(false)
    }
  }

  async function handleAsk(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    await sendChat(question.trim(), 'question')
  }

  async function handleCollectionAnalysis(mode: 'comparison' | 'synthesis') {
    const prompt = question.trim() || (
      mode === 'comparison'
        ? 'Compare the selected papers across their reported research dimensions.'
        : 'Synthesize the selected research-paper collection.'
    )
    await sendChat(prompt, mode)
  }

  function startNewChat() {
    const newChatId = crypto.randomUUID()
    localStorage.setItem(CHAT_ID_STORAGE_KEY, newChatId)
    setIsChatLoading(true)
    paperSelectionInitialized.current = false
    setChatTurns([])
    setSelectedPaperIds([])
    setQuestion('')
    setChatId(newChatId)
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
      {successMessage && <div className="success-banner" role="status">{successMessage}</div>}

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

        <div className="upload-actions">
          <button
            type="button"
            className="primary-button"
            disabled={selectedFiles.length === 0 || isUploading}
            onClick={handleUpload}
          >
            {isUploading ? 'Uploading…' : `Upload ${selectedFiles.length || ''} file${selectedFiles.length === 1 ? '' : 's'}`}
          </button>
          <button
            type="button"
            className="link-button"
            disabled={selectedFiles.length === 0 || isUploading}
            onClick={() => setSelectedFiles([])}
          >
            Clear selection
          </button>
        </div>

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
          <h2>Ask about your papers</h2>
          <button type="button" className="link-button" onClick={startNewChat} disabled={isAsking}>
            New chat
          </button>
        </div>
        {readyPapers.length === 0 ? (
          <p className="muted">Upload a paper and wait for processing to finish before asking a question.</p>
        ) : (
          <>
            <fieldset className="paper-picker">
              <legend>Papers in this chat</legend>
              {readyPapers.map((paper) => (
                <label key={paper.id}>
                  <input
                    type="checkbox"
                    checked={selectedPaperIds.includes(paper.id)}
                    onChange={(event) => {
                      setSelectedPaperIds((current) => (
                        event.target.checked
                          ? [...current, paper.id]
                          : current.filter((paperId) => paperId !== paper.id)
                      ))
                    }}
                  />
                  {paper.filename}
                </label>
              ))}
            </fieldset>
            <form className="chat-form" onSubmit={handleAsk}>
              <label htmlFor="paper-question">Your question</label>
              <textarea
                id="paper-question"
                className="question-input"
                value={question}
                onChange={(event) => setQuestion(event.target.value)}
                placeholder="Ask a question about the selected papers..."
                rows={4}
                maxLength={4000}
                disabled={isAsking}
              />
              <button
                type="submit"
                className="primary-button"
                disabled={isAsking || !question.trim()}
              >
                {isAsking ? 'Thinking…' : 'Ask'}
              </button>
            </form>
            <p className="hint">
              Comparison and synthesis analyze all chunks in the selected papers and may take longer.
            </p>
            <div className="card-actions">
              <button
                type="button"
                className="link-button"
                onClick={() => handleCollectionAnalysis('comparison')}
                disabled={isAsking || chatPaperIds.length < 2}
              >
                Compare selected papers
              </button>
              <button
                type="button"
                className="link-button"
                onClick={() => handleCollectionAnalysis('synthesis')}
                disabled={isAsking || chatPaperIds.length === 0}
              >
                Synthesize selected collection
              </button>
            </div>
          </>
        )}
        {isChatLoading ? (
          <p className="muted">Loading chat history…</p>
        ) : chatTurns.length > 0 ? (
          <ol className="chat-history">
            {chatTurns.map((turn, index) => {
              const citedSources = getCitedSources(turn)
              return (
                <li className="chat-turn" key={`${index}-${turn.question}`}>
                  <div>
                    <strong>You</strong>
                    <p>{turn.question}</p>
                  </div>
                  <div>
                    <strong>ResearchIQ</strong>
                    <p className="chat-answer">{turn.answer}</p>
                    {turn.sources.length > 0 && (
                      <div>
                        <strong>References</strong>
                        {citedSources.length > 0 ? (
                          <ul className="chat-sources">
                            {citedSources.map((source) => {
                              const filename = papers.find((paper) => paper.id === source.paper_id)?.filename
                                ?? (source.filename !== 'Unknown paper' ? source.filename : 'Paper')
                              return (
                                <li key={source.chunk_id}>
                                  [{source.label}] {filename}
                                  {formatSourcePages(source) && ` · ${formatSourcePages(source)}`}
                                </li>
                              )
                            })}
                          </ul>
                        ) : (
                          <p>No reference.</p>
                        )}
                      </div>
                    )}
                  </div>
                </li>
              )
            })}
          </ol>
        ) : (
          <p className="muted">No questions in this chat yet.</p>
        )}
      </section>

      <section className="card">
        <div className="card-header">
          <h2>Papers</h2>
          <div className="card-actions">
            <button
              type="button"
              className="link-button"
              onClick={handleClearPending}
              disabled={!hasPendingPapers || isClearingQueue || isUploading}
            >
              {isClearingQueue ? 'Clearing…' : 'Clear pending queue'}
            </button>
            <button type="button" className="link-button" onClick={refreshPapers} disabled={isClearingQueue}>
              Refresh
            </button>
          </div>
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

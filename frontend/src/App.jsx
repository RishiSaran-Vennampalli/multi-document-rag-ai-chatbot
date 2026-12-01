import { useState, useEffect, useCallback } from 'react'
import ReactMarkdown from 'react-markdown'
import './App.css'

const API_URL = import.meta.env.VITE_API_URL || 'http://127.0.0.1:8000'
const ACCEPTED_TYPES = '.pdf,.docx,.txt,application/pdf,application/vnd.openxmlformats-officedocument.wordprocessingml.document,text/plain'

function App() {
  const [messages, setMessages] = useState([])
  const [conversations, setConversations] = useState([])
  const [conversationId, setConversationId] = useState(null)
  const [question, setQuestion] = useState('')
  const [loading, setLoading] = useState(false)
  const [uploading, setUploading] = useState(false)
  const [uploadMessage, setUploadMessage] = useState('')
  const [documents, setDocuments] = useState([])
  const [selectedDocumentIds, setSelectedDocumentIds] = useState([])
  const [documentLoading, setDocumentLoading] = useState(false)
  const [documentError, setDocumentError] = useState('')

  const loadConversations = useCallback(async () => {
    try {
      const response = await fetch(`${API_URL}/conversations`)
      if (!response.ok) throw new Error('Unable to load conversations')
      const data = await response.json()
      setConversations(data.conversations || [])
    } catch (error) {
      console.error('Conversation loading error:', error)
    }
  }, [])

  const loadDocuments = useCallback(async () => {
    setDocumentLoading(true)
    setDocumentError('')
    try {
      const response = await fetch(`${API_URL}/documents`)
      const data = await response.json()
      if (!response.ok) throw new Error(data.detail || 'Unable to load documents')
      const items = data.documents || []
      setDocuments(items)
      setSelectedDocumentIds(previous =>
        previous.filter(id => items.some(doc => doc.id === id && doc.status === 'processed'))
      )
    } catch (error) {
      console.error('Document loading error:', error)
      setDocumentError(error.message)
    } finally {
      setDocumentLoading(false)
    }
  }, [])

  useEffect(() => {
    loadConversations()
    loadDocuments()
  }, [loadConversations, loadDocuments])

  const openConversation = async (id) => {
    if (loading || uploading) return
    try {
      const response = await fetch(`${API_URL}/conversations/${id}/messages`)
      if (!response.ok) throw new Error('Unable to open conversation')
      const data = await response.json()
      setConversationId(id)
      setMessages((data.messages || []).map(message => ({
        role: message.role,
        content: message.content,
        sources: [],
        mode: 'GENERAL'
      })))
      setQuestion('')
      setUploadMessage('')
    } catch (error) {
      console.error('Conversation error:', error)
      alert(error.message)
    }
  }

  const newChat = () => {
    if (loading || uploading) return
    setMessages([])
    setConversationId(null)
    setQuestion('')
    setUploadMessage('')
  }

  const renameConversation = async (id, currentTitle) => {
    if (loading || uploading) return
    const newTitle = window.prompt('Enter a new conversation title:', currentTitle)
    if (newTitle === null) return
    const title = newTitle.trim()
    if (!title || title.length > 100) {
      alert(!title ? 'Conversation title cannot be empty.' : 'Title cannot exceed 100 characters.')
      return
    }
    if (title === currentTitle) return
    try {
      const response = await fetch(`${API_URL}/conversations/${id}/rename`, {
        method: 'PATCH',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ title })
      })
      const data = await response.json()
      if (!response.ok) throw new Error(data.detail || 'Unable to rename conversation')
      await loadConversations()
    } catch (error) {
      console.error('Rename error:', error)
      alert(error.message)
    }
  }

  const removeConversation = async (id) => {
    if (loading || uploading) return
    if (!window.confirm('Are you sure you want to delete this conversation?')) return
    try {
      const response = await fetch(`${API_URL}/conversations/${id}`, { method: 'DELETE' })
      if (!response.ok) throw new Error('Unable to delete conversation')
      if (conversationId === id) {
        setConversationId(null)
        setMessages([])
      }
      await loadConversations()
    } catch (error) {
      alert(error.message)
    }
  }

  const toggleDocumentSelection = (id) => {
    setSelectedDocumentIds(previous =>
      previous.includes(id) ? previous.filter(item => item !== id) : [...previous, id]
    )
  }

  const handleUpload = async (event) => {
    const input = event.currentTarget
    const file = input.files?.[0]
    if (!file) return
    const extension = file.name.split('.').pop()?.toLowerCase()
    if (!['pdf', 'docx', 'txt'].includes(extension)) {
      setUploadMessage('Please select a PDF, DOCX, or TXT file.')
      input.value = ''
      return
    }
    if (file.size > 20 * 1024 * 1024) {
      setUploadMessage('File is too large. Maximum upload size is 20 MB.')
      input.value = ''
      return
    }

    const formData = new FormData()
    formData.append('file', file)
    setUploading(true)
    setUploadMessage(`Uploading and processing ${file.name}...`)
    try {
      const response = await fetch(`${API_URL}/documents/upload`, {
        method: 'POST',
        body: formData
      })
      const data = await response.json()
      if (!response.ok) throw new Error(data.detail || 'Document upload failed.')
      setUploadMessage(`Successfully processed ${data.filename} — ${data.chunk_count} chunks.`)
      await loadDocuments()
      if (data.document_id) {
        setSelectedDocumentIds(previous =>
          previous.includes(data.document_id) ? previous : [...previous, data.document_id]
        )
      }
    } catch (error) {
      setUploadMessage(`Upload failed: ${error.message}`)
      await loadDocuments()
    } finally {
      setUploading(false)
      input.value = ''
    }
  }

  const deleteDocument = async (document) => {
    if (loading || uploading) return
    if (!window.confirm(`Delete "${document.filename}"? This removes its file index and database record.`)) return
    try {
      const response = await fetch(`${API_URL}/documents/${document.id}`, { method: 'DELETE' })
      const data = await response.json().catch(() => ({}))
      if (!response.ok) throw new Error(data.detail || 'Unable to delete document')
      setSelectedDocumentIds(previous => previous.filter(id => id !== document.id))
      await loadDocuments()
    } catch (error) {
      alert(error.message)
    }
  }

  const sendMessage = async (text = question) => {
    if (!text.trim() || loading || uploading) return
    const userQuestion = text.trim()
    const history = messages.map(message => ({ role: message.role, content: message.content }))
    const activeConversationId = conversationId
    const useSelected = selectedDocumentIds.length > 0

    setMessages(previous => [
      ...previous,
      { role: 'user', content: userQuestion },
      { role: 'assistant', content: '', sources: [], mode: 'GENERAL' }
    ])
    setQuestion('')
    setLoading(true)

    try {
      const response = await fetch(`${API_URL}/chat/stream`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          question: userQuestion,
          history,
          conversation_id: activeConversationId,
          selection_mode: useSelected ? 'selected' : 'all',
          document_ids: useSelected ? selectedDocumentIds : []
        })
      })
      if (!response.ok) {
        const errorData = await response.json()
        throw new Error(errorData.detail || 'Unable to generate an answer.')
      }
      if (!response.body) throw new Error('Streaming is not supported.')

      const reader = response.body.getReader()
      const decoder = new TextDecoder()
      let buffer = ''
      let streamError = null
      let receivedConversationId = activeConversationId

      const processEvent = (event) => {
        for (const line of event.split(/\r?\n/)) {
          if (!line.startsWith('data: ')) continue
          const payload = line.slice(6)
          if (payload === '[DONE]') continue
          const data = JSON.parse(payload)
          if (data.type === 'error') {
            streamError = data.content
            continue
          }
          if (data.type === 'metadata') {
            if (data.conversation_id) {
              receivedConversationId = data.conversation_id
              setConversationId(data.conversation_id)
            }
            setMessages(previous => {
              const updated = [...previous]
              const last = updated.length - 1
              if (last < 0) return previous
              updated[last] = { ...updated[last], mode: data.mode, sources: data.sources || [] }
              return updated
            })
          }
          if (data.type === 'text') {
            setMessages(previous => {
              const updated = [...previous]
              const last = updated.length - 1
              if (last < 0) return previous
              updated[last] = { ...updated[last], content: updated[last].content + data.content }
              return updated
            })
          }
        }
      }

      while (true) {
        const { value, done } = await reader.read()
        if (done) break
        buffer += decoder.decode(value, { stream: true })
        const events = buffer.split(/\r?\n\r?\n/)
        buffer = events.pop() || ''
        events.forEach(processEvent)
      }
      buffer += decoder.decode()
      if (buffer.trim()) processEvent(buffer)
      if (streamError) throw new Error(streamError)
      if (receivedConversationId) setConversationId(receivedConversationId)
      await loadConversations()
    } catch (error) {
      setMessages(previous => {
        const updated = [...previous]
        const last = updated.length - 1
        if (last < 0) return previous
        updated[last] = { ...updated[last], content: `Error: ${error.message}` }
        return updated
      })
    } finally {
      setLoading(false)
    }
  }

  const formatFileSize = (bytes) => {
    if (!Number.isFinite(bytes)) return 'Size unavailable'
    if (bytes < 1024) return `${bytes} B`
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`
    return `${(bytes / (1024 * 1024)).toFixed(1)} MB`
  }

  const fileIcon = (type) => ({ pdf: '📕', docx: '📘', txt: '📄' }[type] || '📁')
  const statusLabel = (status) => ({
    processed: 'Ready',
    processing: 'Processing',
    failed: 'Failed'
  }[status] || status || 'Pending')

  return (
    <div className="app">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-icon">R</div>
          <h2>RAG Assistant</h2>
        </div>

        <button className="new-chat" onClick={newChat} disabled={loading || uploading}>
          + New Chat
        </button>

        <label className={`new-chat upload-button ${uploading ? 'is-disabled' : ''}`}>
          {uploading ? '⏳ Processing document...' : '＋ Upload document'}
          <input
            type="file"
            accept={ACCEPTED_TYPES}
            onChange={handleUpload}
            disabled={uploading || loading}
            hidden
          />
        </label>
        {uploadMessage && <p className="upload-message">{uploadMessage}</p>}

        <div className="sidebar-section document-library">
          <div className="section-heading">
            <p>DOCUMENT LIBRARY</p>
            <button className="refresh-documents" onClick={loadDocuments} disabled={documentLoading} title="Refresh documents">↻</button>
          </div>
          {documentLoading && <span className="empty-history">Loading documents...</span>}
          {documentError && <span className="document-error">{documentError}</span>}
          {!documentLoading && documents.length === 0 && <span className="empty-history">No documents uploaded yet.</span>}

          <div className="document-list">
            {documents.map(document => (
              <div className="document-item" key={document.id}>
                <label className="document-select" title="Include this document in chat">
                  <input
                    type="checkbox"
                    checked={selectedDocumentIds.includes(document.id)}
                    onChange={() => toggleDocumentSelection(document.id)}
                    disabled={document.status !== 'processed' || loading || uploading}
                  />
                  <span className="document-icon">{fileIcon(document.file_type)}</span>
                  <span className="document-info">
                    <span className="document-filename">{document.filename}</span>
                    <span className={`document-status status-${document.status}`}>{statusLabel(document.status)}</span>
                  </span>
                </label>
                <button className="document-delete" onClick={() => deleteDocument(document)} disabled={loading || uploading} title={`Delete ${document.filename}`}>×</button>
              </div>
            ))}
          </div>
          <p className="selection-hint">
            {selectedDocumentIds.length
              ? `${selectedDocumentIds.length} selected — chat searches selected files`
              : 'No selection — chat searches all processed files'}
          </p>
        </div>

        <div className="sidebar-section">
          <p>YOUR CHATS</p>
          <div className="conversation-list">
            {conversations.length === 0 ? (
              <span className="empty-history">No saved conversations yet.</span>
            ) : conversations.map(conversation => (
              <div className={`conversation-item ${conversationId === conversation.id ? 'active' : ''}`} key={conversation.id}>
                <button className="conversation-open" onClick={() => openConversation(conversation.id)} disabled={loading || uploading} title={conversation.title}>
                  💬 {conversation.title}
                </button>
                <button className="conversation-rename" onClick={() => renameConversation(conversation.id, conversation.title)} disabled={loading || uploading} title="Rename conversation">✎</button>
                <button className="conversation-delete" onClick={() => removeConversation(conversation.id)} disabled={loading || uploading} title="Delete conversation">×</button>
              </div>
            ))}
          </div>
        </div>

        <div className="sidebar-bottom">
          <div className="user-profile">
            <div className="avatar">RS</div>
            <div><strong>My Workspace</strong><span>AI Document Assistant</span></div>
          </div>
        </div>
      </aside>

      <main className="main-content">
        <header className="topbar">
          <span>AI Document Assistant</span>
          <div className="status"><span className="status-dot"></span>AI Online</div>
        </header>

        <section className="chat-area">
          {messages.length === 0 ? (
            <div className="welcome">
              <div className="welcome-icon">✦</div>
              <h1>How can I help you today?</h1>
              <p>Chat with AI, ask questions, or upload PDF, DOCX and TXT documents to explore your files.</p>
              <div className="suggestions">
                <button onClick={() => sendMessage('Hey! How are you?')} disabled={uploading || loading}>Casual conversation</button>
                <button onClick={() => sendMessage('Explain artificial intelligence.')} disabled={uploading || loading}>Explain AI</button>
                <button onClick={() => sendMessage('Summarize my uploaded documents.')} disabled={uploading || loading}>Summarize my documents</button>
              </div>
            </div>
          ) : (
            <div className="messages">
              {messages.map((message, index) => (
                <div className={`message ${message.role}`} key={index}>
                  <div className="message-avatar">{message.role === 'user' ? 'You' : 'AI'}</div>
                  <div className="message-body">
                    <strong>{message.role === 'user' ? 'You' : 'Assistant'}</strong>
                    <div className="message-content">
                      {message.role === 'assistant' ? <ReactMarkdown>{message.content}</ReactMarkdown> : <p>{message.content}</p>}
                      {loading && message.role === 'assistant' && index === messages.length - 1 && !message.content && (
                        <span className="streaming-cursor"><span></span><span></span><span></span></span>
                      )}
                    </div>
                    {message.mode && (
                      <span className="chat-mode">
                        {message.mode === 'GENERAL' ? 'General chat' : message.mode === 'DOCUMENT' ? 'Document-based answer' : 'Hybrid answer'}
                      </span>
                    )}
                    {message.sources?.length > 0 && (
                      <div className="sources">
                        <strong>Sources</strong>
                        {message.sources.map((source, sourceIndex) => (
                          <span key={`${source.document_id}-${source.chunk_index}-${sourceIndex}`}>
                            {source.filename || 'Document'}{source.page_number ? ` · Page ${source.page_number}` : ''}
                          </span>
                        ))}
                      </div>
                    )}
                  </div>
                </div>
              ))}
            </div>
          )}
        </section>

        <div className="input-area">
          <form onSubmit={event => { event.preventDefault(); sendMessage() }}>
            <input
              type="text"
              placeholder="Message your AI assistant..."
              value={question}
              onChange={event => setQuestion(event.target.value)}
              disabled={loading || uploading}
            />
            <button type="submit" disabled={!question.trim() || loading || uploading}>↑</button>
          </form>
          <p>AI can make mistakes. Verify important information with your sources.</p>
        </div>
      </main>
    </div>
  )
}

export default App

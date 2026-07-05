import { useState, useRef, useEffect, useCallback } from 'react';
import { PaperPlaneTilt } from '@phosphor-icons/react';
import Sidebar from './components/Sidebar';
import ChatMessage from './components/ChatMessage';
import Toast from './components/Toast';
import { sendChat } from './api';
import type { Source } from './api';

interface Message {
  id: string;
  messageId?: number;       // backend ID (only for assistant messages)
  role: 'user' | 'assistant';
  content: string;
  confidence?: number;
  sources?: Source[];
}

interface Document {
  id: number;
  filename: string;
  status: 'processing' | 'ready' | 'failed';
  chunk_count: number;
}

interface ToastItem {
  id: string;
  message: string;
  type: 'success' | 'error';
}

const SUGGESTIONS = [
  'What is the main topic of the uploaded documents?',
  'Summarise the key points from the document.',
  'What procedures are described in the documentation?',
  'Find information about error handling.',
];

function TypingIndicator() {
  return (
    <div className="typing-indicator" aria-label="AI is thinking" aria-live="polite">
      <div className="avatar ai" aria-hidden="true">
        <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
          <circle cx="12" cy="12" r="3" />
          <path d="M12 1v4M12 19v4M4.22 4.22l2.83 2.83M16.95 16.95l2.83 2.83M1 12h4M19 12h4M4.22 19.78l2.83-2.83M16.95 7.05l2.83-2.83" />
        </svg>
      </div>
      <div className="typing-dots">
        <span className="typing-dot" />
        <span className="typing-dot" />
        <span className="typing-dot" />
      </div>
    </div>
  );
}

export default function App() {
  const [messages, setMessages] = useState<Message[]>([]);
  const [documents, setDocuments] = useState<Document[]>([]);
  const [query, setQuery] = useState('');
  const [loading, setLoading] = useState(false);
  const [toasts, setToasts] = useState<ToastItem[]>([]);
  const listEndRef = useRef<HTMLDivElement>(null);
  const textareaRef = useRef<HTMLTextAreaElement>(null);

  // Auto-scroll to bottom on new messages
  useEffect(() => {
    listEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages, loading]);

  // Auto-resize textarea
  useEffect(() => {
    const ta = textareaRef.current;
    if (!ta) return;
    ta.style.height = 'auto';
    ta.style.height = `${ta.scrollHeight}px`;
  }, [query]);

  const showToast = useCallback((message: string, type: 'success' | 'error') => {
    const id = crypto.randomUUID();
    setToasts((prev) => [...prev, { id, message, type }]);
    setTimeout(() => {
      setToasts((prev) => prev.filter((t) => t.id !== id));
    }, 4000);
  }, []);

  const handleSend = useCallback(async (text?: string) => {
    const q = (text ?? query).trim();
    if (!q || loading) return;

    setQuery('');
    setMessages((prev) => [
      ...prev,
      { id: crypto.randomUUID(), role: 'user', content: q },
    ]);
    setLoading(true);

    try {
      const res = await sendChat(q);
      setMessages((prev) => [
        ...prev,
        {
          id: crypto.randomUUID(),
          messageId: res.message_id,
          role: 'assistant',
          content: res.answer,
          confidence: res.confidence,
          sources: res.sources,
        },
      ]);
    } catch (err: unknown) {
      const detail =
        (err as { response?: { data?: { detail?: string } } })?.response?.data?.detail ||
        'Failed to get a response. Is the backend running?';
      showToast(detail, 'error');
      // Show error inline too
      setMessages((prev) => [
        ...prev,
        {
          id: crypto.randomUUID(),
          role: 'assistant',
          content: `⚠️ ${detail}`,
          confidence: 0,
          sources: [],
        },
      ]);
    } finally {
      setLoading(false);
      setTimeout(() => textareaRef.current?.focus(), 50);
    }
  }, [query, loading, showToast]);

  const onKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      handleSend();
    }
  };

  const canSend = query.trim().length > 0 && !loading;

  return (
    <div className="app-shell">
      <Sidebar
        documents={documents}
        onDocumentAdded={(doc) => setDocuments((prev) => [doc, ...prev])}
        onToast={showToast}
      />

      <main className="chat-main" id="main-content">
        {/* Skip link for keyboard nav */}
        <a
          href="#chat-input"
          style={{
            position: 'absolute',
            left: '-9999px',
            top: 'auto',
            width: '1px',
            height: '1px',
            overflow: 'hidden',
          }}
          onFocus={(e) => (e.currentTarget.style.left = '16px')}
          onBlur={(e) => (e.currentTarget.style.left = '-9999px')}
        >
          Skip to chat input
        </a>

        {/* Header */}
        <header className="chat-header">
          <div>
            <h1 className="chat-header-title">
              <span className="status-dot" aria-hidden="true" />
              Document Q&A
            </h1>
            <p className="chat-header-subtitle">
              Powered by hybrid RAG · Mistral · Qdrant
            </p>
          </div>
          <div style={{ display: 'flex', alignItems: 'center', gap: 'var(--space-2)', fontSize: 12, color: 'var(--color-muted)' }}>
            <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
              <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z" />
              <polyline points="14 2 14 8 20 8" />
            </svg>
            {documents.filter((d) => d.status === 'ready').length} doc{documents.filter((d) => d.status === 'ready').length !== 1 ? 's' : ''} indexed
          </div>
        </header>

        {/* Messages */}
        <section
          className="message-list"
          role="list"
          aria-label="Conversation"
          aria-live="polite"
          aria-atomic="false"
        >
          {messages.length === 0 ? (
            <div className="empty-state" aria-label="Start a conversation">
              <div className="empty-state-icon" aria-hidden="true">
                <svg width="36" height="36" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round">
                  <circle cx="11" cy="11" r="8" />
                  <path d="m21 21-4.3-4.3" />
                </svg>
              </div>
              <h2>Ask anything about your documents</h2>
              <p>
                Upload a PDF, DOCX, or TXT file using the sidebar, then ask questions.
                The AI searches your knowledge base and cites its sources.
              </p>
              <div className="suggestion-chips" role="list" aria-label="Suggested questions">
                {SUGGESTIONS.map((s) => (
                  <button
                    key={s}
                    className="chip"
                    role="listitem"
                    onClick={() => handleSend(s)}
                    disabled={loading}
                  >
                    {s}
                  </button>
                ))}
              </div>
            </div>
          ) : (
            <>
              {messages.map((msg) => (
                <ChatMessage
                  key={msg.id}
                  id={msg.messageId ?? 0}
                  role={msg.role}
                  content={msg.content}
                  confidence={msg.confidence}
                  sources={msg.sources}
                  onToast={showToast}
                />
              ))}
              {loading && <TypingIndicator />}
            </>
          )}
          <div ref={listEndRef} aria-hidden="true" />
        </section>

        {/* Input bar */}
        <div className="input-bar-wrapper">
          <form
            onSubmit={(e) => { e.preventDefault(); handleSend(); }}
            aria-label="Send a message"
          >
            <div className="input-bar" id="chat-input">
              <label htmlFor="chat-textarea" style={{ position: 'absolute', left: '-9999px' }}>
                Type your question
              </label>
              <textarea
                id="chat-textarea"
                ref={textareaRef}
                className="chat-textarea"
                rows={1}
                placeholder="Ask a question about your documents…"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                onKeyDown={onKeyDown}
                disabled={loading}
                aria-multiline="true"
                aria-label="Chat message input"
              />
              <button
                type="submit"
                className="send-btn"
                disabled={!canSend}
                aria-label="Send message"
              >
                <PaperPlaneTilt weight="fill" />
              </button>
            </div>
          </form>
          <p className="input-hint">
            Press <kbd style={{ background: 'var(--color-surface-elevated)', padding: '1px 5px', borderRadius: 4, fontSize: 10 }}>Enter</kbd> to send · <kbd style={{ background: 'var(--color-surface-elevated)', padding: '1px 5px', borderRadius: 4, fontSize: 10 }}>Shift+Enter</kbd> for new line
          </p>
        </div>
      </main>

      {/* Toast notifications */}
      <div className="toast-container" aria-live="assertive" aria-atomic="true">
        {toasts.map((t) => (
          <Toast key={t.id} message={t.message} type={t.type} />
        ))}
      </div>
    </div>
  );
}

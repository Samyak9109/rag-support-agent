import { useState } from 'react';
import { ThumbsUp, ThumbsDown } from '@phosphor-icons/react';
import ReactMarkdown from 'react-markdown';
import { submitFeedback } from '../api';
import type { Source } from '../api';

interface ChatMessageProps {
  id: number;
  role: 'user' | 'assistant';
  content: string;
  confidence?: number;
  sources?: Source[];
  onToast: (msg: string, type: 'success' | 'error') => void;
}

export default function ChatMessage({
  id,
  role,
  content,
  confidence,
  sources,
  onToast,
}: ChatMessageProps) {
  const [sourcesOpen, setSourcesOpen] = useState(false);
  const [feedback, setFeedback] = useState<1 | -1 | null>(null);

  const handleFeedback = async (rating: 1 | -1) => {
    if (feedback !== null) return;
    try {
      await submitFeedback(id, rating);
      setFeedback(rating);
      onToast(rating === 1 ? 'Thanks for the positive feedback!' : 'Thanks — we\'ll improve.', 'success');
    } catch {
      onToast('Failed to submit feedback.', 'error');
    }
  };

  if (role === 'user') {
    return (
      <div className="message-row user" role="listitem">
        <div className="avatar user" aria-hidden="true">
          <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round">
            <path d="M20 21v-2a4 4 0 0 0-4-4H8a4 4 0 0 0-4 4v2" />
            <circle cx="12" cy="7" r="4" />
          </svg>
        </div>
        <div className="bubble user" role="article" aria-label="Your message">
          {content}
        </div>
      </div>
    );
  }

  // Confidence percentage clamp
  const confidencePct = confidence != null ? Math.min(100, Math.max(0, confidence * 100)) : null;

  return (
    <div className="message-row" role="listitem">
      <div className="avatar ai" aria-hidden="true">
        <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
          <circle cx="12" cy="12" r="3" />
          <path d="M12 1v4M12 19v4M4.22 4.22l2.83 2.83M16.95 16.95l2.83 2.83M1 12h4M19 12h4M4.22 19.78l2.83-2.83M16.95 7.05l2.83-2.83" />
        </svg>
      </div>

      <div style={{ display: 'flex', flexDirection: 'column', gap: 'var(--space-2)', flex: 1, minWidth: 0 }}>
        <div className="bubble ai" role="article" aria-label="AI response">
          <ReactMarkdown>{content}</ReactMarkdown>
        </div>

        {/* Confidence indicator */}
        {confidencePct !== null && (
          <div className="confidence-row" aria-label={`Confidence: ${confidencePct.toFixed(0)}%`}>
            <span className="confidence-label">Confidence</span>
            <div className="confidence-bar-track" role="progressbar" aria-valuenow={confidencePct} aria-valuemin={0} aria-valuemax={100}>
              <div
                className="confidence-bar-fill"
                style={{ width: `${confidencePct}%` }}
              />
            </div>
            <span className="confidence-label">{confidencePct.toFixed(0)}%</span>
          </div>
        )}

        {/* Sources */}
        {sources && sources.length > 0 && (
          <div className="sources-container">
            <button
              className="sources-toggle"
              onClick={() => setSourcesOpen((v) => !v)}
              aria-expanded={sourcesOpen}
              aria-controls={`sources-${id}`}
            >
              <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z" />
                <polyline points="14 2 14 8 20 8" />
              </svg>
              {sources.length} source{sources.length > 1 ? 's' : ''} retrieved
              <svg
                width="12"
                height="12"
                viewBox="0 0 24 24"
                fill="none"
                stroke="currentColor"
                strokeWidth="2.5"
                strokeLinecap="round"
                strokeLinejoin="round"
                style={{
                  marginLeft: 'auto',
                  transform: sourcesOpen ? 'rotate(180deg)' : 'rotate(0deg)',
                  transition: 'transform 200ms',
                }}
                aria-hidden="true"
              >
                <polyline points="6 9 12 15 18 9" />
              </svg>
            </button>

            {sourcesOpen && (
              <div className="sources-list" id={`sources-${id}`}>
                {sources.map((src, i) => (
                  <div key={i} className="source-item">
                    <span className="source-score">
                      {(src.score * 100).toFixed(0)}%
                    </span>
                    <p className="source-text" title={src.text}>{src.text}</p>
                  </div>
                ))}
              </div>
            )}
          </div>
        )}

        {/* Feedback */}
        <div className="feedback-row" aria-label="Rate this response">
          <span style={{ fontSize: 11, color: 'var(--color-muted)' }}>Was this helpful?</span>
          <button
            className={`feedback-btn ${feedback === 1 ? 'active-up' : ''}`}
            onClick={() => handleFeedback(1)}
            disabled={feedback !== null}
            aria-label="Thumbs up — helpful"
            aria-pressed={feedback === 1}
          >
            <ThumbsUp weight={feedback === 1 ? 'fill' : 'regular'} />
            Yes
          </button>
          <button
            className={`feedback-btn ${feedback === -1 ? 'active-down' : ''}`}
            onClick={() => handleFeedback(-1)}
            disabled={feedback !== null}
            aria-label="Thumbs down — not helpful"
            aria-pressed={feedback === -1}
          >
            <ThumbsDown weight={feedback === -1 ? 'fill' : 'regular'} />
            No
          </button>
        </div>
      </div>
    </div>
  );
}

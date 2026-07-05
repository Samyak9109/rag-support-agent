import React, { useState, useRef } from 'react';
import {
  UploadSimple,
  FilePdf,
  FileDoc,
  FileText,
  CheckCircle,
  XCircle,
  SpinnerGap,
} from '@phosphor-icons/react';
import { uploadDocument } from '../api';
import type { UploadResponse } from '../api';

interface Document {
  id: number;
  filename: string;
  status: 'processing' | 'ready' | 'failed';
  chunk_count: number;
}

interface SidebarProps {
  documents: Document[];
  onDocumentAdded: (doc: Document) => void;
  onToast: (msg: string, type: 'success' | 'error') => void;
}

function fileIcon(filename: string) {
  const ext = filename.split('.').pop()?.toLowerCase();
  if (ext === 'pdf') return <FilePdf weight="fill" />;
  if (ext === 'docx') return <FileDoc weight="fill" />;
  return <FileText weight="fill" />;
}

function statusIcon(status: Document['status']) {
  if (status === 'ready') return <CheckCircle weight="fill" style={{ color: 'var(--color-success)' }} />;
  if (status === 'failed') return <XCircle weight="fill" style={{ color: 'var(--color-destructive)' }} />;
  return <SpinnerGap style={{ color: 'var(--color-warning)', animation: 'spin 1s linear infinite' }} />;
}

export default function Sidebar({ documents, onDocumentAdded, onToast }: SidebarProps) {
  const [dragOver, setDragOver] = useState(false);
  const [uploading, setUploading] = useState(false);
  const inputRef = useRef<HTMLInputElement>(null);

  const handleFile = async (file: File) => {
    setUploading(true);
    try {
      const result: UploadResponse = await uploadDocument(file);
      onDocumentAdded({
        id: result.document_id,
        filename: result.filename,
        status: result.status as Document['status'],
        chunk_count: result.chunk_count,
      });
      onToast(`"${result.filename}" uploaded — ${result.chunk_count} chunks indexed`, 'success');
    } catch (err: unknown) {
      const msg =
        (err as { response?: { data?: { detail?: string } } })?.response?.data?.detail ||
        'Upload failed. Please try again.';
      onToast(msg, 'error');
    } finally {
      setUploading(false);
    }
  };

  const onDrop = (e: React.DragEvent) => {
    e.preventDefault();
    setDragOver(false);
    const file = e.dataTransfer.files[0];
    if (file) handleFile(file);
  };

  const onChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (file) handleFile(file);
    e.target.value = '';
  };

  return (
    <aside className="sidebar" aria-label="Documents sidebar">
      {/* Logo */}
      <div className="sidebar-header">
        <div className="logo-mark" aria-hidden="true">
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
            <circle cx="11" cy="11" r="8" />
            <path d="m21 21-4.3-4.3" />
          </svg>
        </div>
        <div className="logo-text">
          <span className="logo-name">RAG Agent</span>
          <span className="logo-tagline">Document Intelligence</span>
        </div>
      </div>

      {/* Navigation */}
      <div className="sidebar-section">
        <div className="sidebar-section-title">Navigation</div>
        <ul className="nav-list" role="list">
          <li>
            <div className="nav-item active" role="button" tabIndex={0} aria-current="page">
              <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                <path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z" />
              </svg>
              Chat
            </div>
          </li>
          <li>
            <div className="nav-item" role="button" tabIndex={0}>
              <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z" />
                <polyline points="14 2 14 8 20 8" />
              </svg>
              Documents
              {documents.length > 0 && (
                <span style={{
                  marginLeft: 'auto',
                  fontSize: '11px',
                  fontWeight: 700,
                  background: 'var(--color-accent-muted)',
                  color: 'var(--color-accent)',
                  padding: '2px 7px',
                  borderRadius: 'var(--radius-full)',
                }}>
                  {documents.length}
                </span>
              )}
            </div>
          </li>
        </ul>
      </div>

      {/* Documents list */}
      {documents.length > 0 && (
        <div className="doc-list" aria-label="Uploaded documents">
          {documents.map((doc) => (
            <div key={doc.id} className="doc-item">
              <span aria-hidden="true" style={{ color: 'var(--color-accent)', width: 14, height: 14, flexShrink: 0 }}>
                {fileIcon(doc.filename)}
              </span>
              <span className="doc-name" title={doc.filename}>{doc.filename}</span>
              <span aria-hidden="true">{statusIcon(doc.status)}</span>
              <span className={`doc-status ${doc.status}`}>{doc.status}</span>
            </div>
          ))}
        </div>
      )}

      {/* Upload zone */}
      <div className="sidebar-upload">
        <div
          className={`upload-dropzone ${dragOver ? 'drag-over' : ''}`}
          onDragOver={(e) => { e.preventDefault(); setDragOver(true); }}
          onDragLeave={() => setDragOver(false)}
          onDrop={onDrop}
          onClick={() => inputRef.current?.click()}
          role="button"
          tabIndex={0}
          aria-label="Upload a document. Supported formats: PDF, DOCX, TXT. Max size 10MB"
          onKeyDown={(e) => e.key === 'Enter' && inputRef.current?.click()}
        >
          <input
            ref={inputRef}
            type="file"
            accept=".pdf,.docx,.txt"
            onChange={onChange}
            aria-hidden="true"
            tabIndex={-1}
          />
          <div className="upload-icon" aria-hidden="true">
            {uploading
              ? <SpinnerGap size={32} style={{ animation: 'spin 1s linear infinite', color: 'var(--color-accent)' }} />
              : <UploadSimple size={32} />}
          </div>
          <span className="upload-label">
            {uploading ? 'Uploading…' : 'Upload Document'}
          </span>
          <span className="upload-sublabel">PDF, DOCX, TXT · max 10 MB</span>
        </div>
      </div>

      <style>{`
        @keyframes spin { from { transform: rotate(0deg); } to { transform: rotate(360deg); } }
      `}</style>
    </aside>
  );
}

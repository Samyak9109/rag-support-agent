import axios from 'axios';

const BASE_URL = 'http://localhost:8000';

export const api = axios.create({
  baseURL: BASE_URL,
  timeout: 60000,
});

export interface UploadResponse {
  document_id: number;
  filename: string;
  status: string;
  chunk_count: number;
}

export interface Source {
  document_id: number;
  text: string;
  score: number;
}

export interface ChatResponse {
  message_id: number;
  answer: string;
  confidence: number;
  sources: Source[];
}

export interface FeedbackResponse {
  status: string;
  message_id: number;
  rating: number;
}

export async function uploadDocument(file: File): Promise<UploadResponse> {
  const form = new FormData();
  form.append('file', file);
  const { data } = await api.post<UploadResponse>('/upload', form, {
    headers: { 'Content-Type': 'multipart/form-data' },
  });
  return data;
}

export async function sendChat(query: string): Promise<ChatResponse> {
  const { data } = await api.post<ChatResponse>('/chat', { query });
  return data;
}

export async function submitFeedback(
  message_id: number,
  rating: 1 | -1,
  comment?: string
): Promise<FeedbackResponse> {
  const { data } = await api.post<FeedbackResponse>('/feedback', {
    message_id,
    rating,
    comment,
  });
  return data;
}

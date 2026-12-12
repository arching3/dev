import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

export default defineConfig({
  plugins: [react()],
  // allowedHosts: `ngrok http 5173`로 개발 서버를 터널링할 때 ngrok 도메인 Host 헤더를 허용한다.
  server: { proxy: { '/api': 'http://127.0.0.1:8000' }, allowedHosts: ['.ngrok-free.app', '.ngrok-free.dev', '.ngrok.app', '.ngrok.dev', '.ngrok.io'] },
  test: { environment: 'jsdom', setupFiles: './src/test-setup.js' },
});
